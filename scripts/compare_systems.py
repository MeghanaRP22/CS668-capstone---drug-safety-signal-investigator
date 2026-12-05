"""DSI-44: single agent (B4) vs multi-agent, on the same 133 pairs the baselines can score.

Run from the repo root, after both backtests have finished:
    python scripts/compare_systems.py                       # base model (qwen2.5:3b)
    python scripts/compare_systems.py --model dsi-qwen      # fine-tuned model

Prints, for each system: TP/FN/FP/TN, sensitivity and specificity with 95% Wilson intervals,
correct answers; then McNemar's exact test on the pairs where the two systems disagree; then how
often the single agent read the label correctly and wrote a report that passes the Critic's checks.
Also saves reports/backtest/compare_single_vs_multi_<model>_<N>m.json.
"""
import argparse
import json
from math import comb, sqrt

from dsi.backtest import OUT_DIR, comparable_keys, confusion, out_path, read_rows


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return round(min(1.0, 2 * tail), 4)


def correct(r: dict) -> bool:
    return (str(r["flag"]) == "True") == (int(r["positive"]) == 1)


def main(model: str, months: int) -> dict:
    keys = comparable_keys(months)
    systems = {"multi_agent": out_path("agents", months, model), "single_agent": out_path("single_agent", months, model)}
    rows = {}
    for name, path in systems.items():
        if not path.exists():
            raise SystemExit(f"Missing {path}. Run: DSI_MODEL={model} python scripts/backtest_agents.py "
                             f"--system {'agents' if name == 'multi_agent' else 'single_agent'} --months {months}")
        rows[name] = {(r["drug"], r["event"]): r for r in read_rows(path)
                      if str(r.get("flag")) in ("True", "False") and (r["drug"], r["event"]) in keys}

    shared = sorted(set(rows["multi_agent"]) & set(rows["single_agent"]))
    out = {"model": model, "months": months, "pairs": len(shared), "systems": {}}
    print(f"Model {model} | {months} months before | {len(shared)} pairs scored by both systems\n")
    for name in systems:
        rs = [rows[name][k] for k in shared]
        m = confusion(rs)
        m["sensitivity_ci"] = wilson(m["tp"], m["tp"] + m["fn"])
        m["specificity_ci"] = wilson(m["tn"], m["tn"] + m["fp"])
        m["correct"] = m["tp"] + m["tn"]
        out["systems"][name] = m
        print(f"{name:13} TP={m['tp']:3} FN={m['fn']:3} FP={m['fp']:3} TN={m['tn']:3}  "
              f"sens={m['sensitivity']} {m['sensitivity_ci']}  spec={m['specificity']} {m['specificity_ci']}  "
              f"correct={m['correct']}/{len(shared)}")

    only_multi = [k for k in shared if correct(rows["multi_agent"][k]) and not correct(rows["single_agent"][k])]
    only_single = [k for k in shared if correct(rows["single_agent"][k]) and not correct(rows["multi_agent"][k])]
    p = mcnemar_exact(len(only_multi), len(only_single))
    out["mcnemar"] = {"multi_right_single_wrong": len(only_multi), "single_right_multi_wrong": len(only_single), "p": p}
    print(f"\nDisagreements: multi-agent right & single wrong = {len(only_multi)}, "
          f"single right & multi wrong = {len(only_single)}  ->  McNemar exact p = {p}")

    single = [rows["single_agent"][k] for k in shared]
    for col, words in (("label_correct", "read the label correctly"),
                       ("report_ok", "wrote a report that passes the Critic's code checks")):
        vals = [int(r[col]) for r in single if str(r.get(col, "")) in ("0", "1")]
        share = round(sum(vals) / len(vals), 3) if vals else None
        out[f"single_{col}"] = {"n": len(vals), "share": share}
        print(f"Single agent {words}: {sum(vals)}/{len(vals)} ({share})")
    bad = [r["report_problems"] for r in single if str(r.get("report_ok")) == "0"]
    kinds = {"no citation": "cites no evidence", "wrong number": "numbers not found",
             "unknown citation": "does not exist", "causal wording": "causal wording", "bad category": "category must"}
    out["single_report_problems"] = {k: sum(v in b for b in bad) for k, v in kinds.items()}
    print("  report problems (pairs):", out["single_report_problems"])

    path = OUT_DIR / f"compare_single_vs_multi_{model.replace(':', '-')}_{months}m.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:3b")
    ap.add_argument("--months", type=int, choices=(6, 12, 24), default=12)
    a = ap.parse_args()
    main(a.model, a.months)

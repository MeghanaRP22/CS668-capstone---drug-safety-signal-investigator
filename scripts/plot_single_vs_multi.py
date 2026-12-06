"""DSI-44: chart of single agent vs multi-agent, made from the real backtest results.

Run from the repo root, after the backtests have finished:
    python scripts/plot_single_vs_multi.py
    python scripts/plot_single_vs_multi.py --months 12 --out reports/figures/single_vs_multi.png

Reads (nothing is typed in by hand):
    reports/backtest/single_agent_qwen2.5-3b_12m.csv   single agent (B4)
    reports/backtest/agents_qwen2.5-3b_12m.csv         multi-agent, base model
    reports/backtest/agents_dsi-qwen_12m.csv           multi-agent, fine-tuned model (optional)
    reports/backtest/states/agents_qwen2.5-3b_12m/     saved investigations: did each final report pass the Critic?
    reports/baselines_harpaz.csv                       which pairs the baselines can score (133 at 12 months)

Draws three panels:
    1. correct answers (TP + TN)
    2. false alarms (FP)
    3. final reports that pass the Critic's code checks (citations, numbers, causal words)
and prints the numbers it used.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from dsi.backtest import OUT_DIR, comparable_keys, confusion, out_path, read_rows  # noqa: E402

BASE, TUNED = "qwen2.5:3b", "dsi-qwen"
COLORS = {"single": "#E07B39", "multi_base": "#2F6DB5", "multi_ft": "#7FA7D9"}


def scored(path: Path, keys: set) -> list[dict]:
    return [r for r in read_rows(path)
            if str(r.get("flag")) in ("True", "False") and (r["drug"], r["event"]) in keys]


def single_report_pass(rows: list[dict]) -> float | None:
    """Share of single-agent reports that pass the Critic's code checks (column report_ok)."""
    vals = [int(r["report_ok"]) for r in rows if str(r.get("report_ok")) in ("0", "1")]
    return sum(vals) / len(vals) if vals else None


def multi_report_pass(state_dir: Path, keys: set) -> float | None:
    """Share of multi-agent final reports whose LAST Critic verdict passed (from the saved states)."""
    passed = total = 0
    for f in state_dir.glob("*.json"):
        s = json.loads(f.read_text())
        if (s["drug"], s["event"]) not in keys or not s.get("verdicts"):
            continue
        total += 1
        passed += bool(s["verdicts"][-1]["passed"])
    return passed / total if total else None


def label(ax, bars, values, fmt):
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, fmt(v), ha="center", va="bottom", fontsize=11, fontweight="bold")


def main(months: int, out: Path) -> dict:
    keys = comparable_keys(months)
    files = {"single": out_path("single_agent", months, BASE),
             "multi_base": out_path("agents", months, BASE),
             "multi_ft": out_path("agents", months, TUNED)}
    names = {"single": "Single agent", "multi_base": "Multi-agent\n(base)", "multi_ft": "Multi-agent\n(fine-tuned)"}
    for k in ("single", "multi_base"):
        if not files[k].exists():
            raise SystemExit(f"Missing {files[k]} - run that backtest first.")
    systems = [k for k in files if files[k].exists()]

    rows = {k: scored(files[k], keys) for k in systems}
    m = {k: confusion(rows[k]) for k in systems}
    correct = {k: m[k]["tp"] + m[k]["tn"] for k in systems}
    false_alarms = {k: m[k]["fp"] for k in systems}
    passes = {"single": single_report_pass(rows["single"]),
              "multi_base": multi_report_pass(OUT_DIR / "states" / f"agents_{BASE.replace(':', '-')}_{months}m", keys)}

    print(f"{months} months before | pairs scored: " + ", ".join(f"{k}={m[k]['scored']}" for k in systems))
    for k in systems:
        print(f"  {k:11} TP={m[k]['tp']:3} FN={m[k]['fn']:3} FP={m[k]['fp']:3} TN={m[k]['tn']:3} "
              f"sens={m[k]['sensitivity']} spec={m[k]['specificity']} correct={correct[k]}")
    print("  reports passing the Critic's checks:",
          {k: (round(v, 3) if v is not None else None) for k, v in passes.items()})

    n = max(m[k]["scored"] for k in systems)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [(axs[0], correct, f"Correct answers (of {n})", lambda v: f"{v}"),
              (axs[1], false_alarms, f"False alarms (of {m['multi_base']['fp'] + m['multi_base']['tn']} safe pairs)", lambda v: f"{v}")]
    for ax, vals, title, fmt in panels:
        ks = list(vals)
        bars = ax.bar([names[k] for k in ks], [vals[k] for k in ks], color=[COLORS[k] for k in ks])
        label(ax, bars, [vals[k] for k in ks], fmt)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylim(0, max(vals.values()) * 1.2)
    ks = [k for k, v in passes.items() if v is not None]
    vals = [passes[k] * 100 for k in ks]
    bars = axs[2].bar([names[k] for k in ks], vals, color=[COLORS[k] for k in ks])
    label(axs[2], bars, vals, lambda v: f"{v:.0f}%")
    axs[2].set_title("Reports passing the Critic's checks", fontsize=12, fontweight="bold")
    axs[2].set_ylim(0, 115)
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Single agent vs multi-agent: same Qwen2.5-3B model, same tools, {n} Harpaz pairs, "
                 f"{months} months early", fontsize=13)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    print(f"\nSaved {out}")
    return {"confusion": m, "correct": correct, "false_alarms": false_alarms, "report_pass": passes}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, choices=(6, 12, 24), default=12)
    ap.add_argument("--out", type=Path, default=Path("reports/figures/single_vs_multi.png"))
    a = ap.parse_args()
    main(a.months, a.out)

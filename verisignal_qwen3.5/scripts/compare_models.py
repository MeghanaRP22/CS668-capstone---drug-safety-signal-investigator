"""Compare VeriSignal arms run with different models, on the tasks they all share.

    uv run --with scipy python scripts/compare_models.py NAME=DIR:METHOD ... [--pair A:B ...]

    uv run --with scipy python scripts/compare_models.py \\
        base=results/models/qwen25_3b:multi  ft=results/models/qwen25_3b_ft:multi \\
        base_single=results/models/qwen25_3b:single  ft_single=results/models/qwen25_3b_ft:single \\
        --pair ft:base --pair ft_single:base_single

For each arm: sensitivity, false alarms, AUC with its 95% CI, plus tool-use health (failed tasks, tasks with no
tool call, tool calls per task), since a fine-tuned model may lose the ability to call tools. Each --pair gets a
paired DeLong test for AUC and exact McNemar tests for detections. Only compare arms that differ in one thing.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("d2", HERE / "draft2_analysis.py")
d2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d2)


def load(path: Path) -> tuple[dict, int]:
    """Latest successful result per (pair, months), and the number of failed attempts."""
    latest, failed = {}, 0
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get("error"):
                failed += 1
            else:
                latest[(r["pair"], r["months"])] = r
    return latest, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="NAME=DIR:METHOD")
    ap.add_argument("--pair", action="append", default=[], help="A:B, compare arm A with arm B")
    a = ap.parse_args()

    arms, failed = {}, {}
    for spec_ in a.arms:
        name, rest = spec_.split("=", 1)
        folder, method = rest.rsplit(":", 1)
        arms[name], failed[name] = load(Path(folder) / f"{method}.jsonl")
    keys = sorted(set.intersection(*(set(r) for r in arms.values())))
    if not keys:
        raise SystemExit("The arms share no completed tasks yet.")
    n_pos = sum(next(iter(arms.values()))[k]["positive"] for k in keys)
    print(f"{len(keys)} shared tasks ({n_pos} true warnings, {len(keys) - n_pos} negative controls)\n")
    print(f"{'arm':14} {'model':26} {'sens':>7} {'false+':>7} {'AUC [95% CI]':>22} {'failed':>7} {'no tool':>8} {'calls':>6}")
    for name, rows in arms.items():
        pos = [rows[k] for k in keys if rows[k]["positive"]]
        neg = [rows[k] for k in keys if not rows[k]["positive"]]
        auc, lo, hi = d2.auc_ci([r["score"] for r in pos], [r["score"] for r in neg])
        calls = [rows[k].get("tool_calls", 0) for k in keys]
        model = rows[keys[0]].get("model") or "-"
        print(f"{name:14} {model:26} {sum(r['flagged'] for r in pos):>3}/{len(pos):<3} "
              f"{sum(r['flagged'] for r in neg):>3}/{len(neg):<3} {auc:>8.3f} [{lo:.3f}, {hi:.3f}] "
              f"{failed[name]:>7} {sum(c == 0 for c in calls):>8} {sum(calls) / len(calls):>6.1f}")
    for p in a.pair:
        x, y = p.split(":")
        rx, ry = arms[x], arms[y]
        pa, na = d2.split(rx, keys)
        pb, nb = d2.split(ry, keys)
        d, lo, hi, pv = d2.delong_paired(pa, na, pb, nb)
        posk = [k for k in keys if rx[k]["positive"]]
        negk = [k for k in keys if not rx[k]["positive"]]
        sa, sb, ps = d2.mcnemar_exact([rx[k]["flagged"] for k in posk], [ry[k]["flagged"] for k in posk])
        fa, fb, pf = d2.mcnemar_exact([rx[k]["flagged"] for k in negk], [ry[k]["flagged"] for k in negk])
        print(f"\n{x} vs {y}: dAUC {d:+.3f} [{lo:.3f}, {hi:.3f}] p={pv:.3f}; true warnings only {x} {sa}, only {y} "
              f"{sb} (McNemar p={ps:.3f}); false alarms only {x} {fa}, only {y} {fb} (p={pf:.3f})")


if __name__ == "__main__":
    main()

"""DSI-43/44: backtest the agent system (or B3 Qwen alone, or B4 single agent) on the 137 Harpaz pairs.

Run from the repo root:
    python scripts/backtest_agents.py --system agents --limit 2          # quick test on 2 pairs
    python scripts/backtest_agents.py --system agents --months 12        # full run (several hours, resumable)
    python scripts/backtest_agents.py --system qwen_alone --months 12    # B3: model only, no data
    python scripts/backtest_agents.py --system single_agent --months 12  # B4: one agent, same tools

The model is chosen with DSI_MODEL (default qwen2.5:3b); the fine-tuned run uses DSI_MODEL=dsi-qwen,
and results go to a separate file per model.
"""
import argparse

from dsi.backtest import SYSTEMS, main

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=SYSTEMS, default="agents")
    ap.add_argument("--months", type=int, choices=(6, 12, 24), default=12)
    ap.add_argument("--limit", type=int, default=None, help="only the first N pairs (quick test)")
    ap.add_argument("--definition", choices=["narrow", "broad"], default="narrow")
    a = ap.parse_args()
    main(a.system, a.months, a.limit, a.definition)
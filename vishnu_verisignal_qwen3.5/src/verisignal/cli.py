"""Command line: uv run verisignal <command>"""
from __future__ import annotations

import argparse
import json

from . import evaluate, evidence, guess


def main() -> None:
    ap = argparse.ArgumentParser(prog="verisignal")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a method on the Harpaz pairs")
    r.add_argument("method", choices=evaluate.METHODS)
    r.add_argument("--months", type=int, nargs="+", default=[24, 12, 6])
    r.add_argument("--limit", type=int, help="run at most this many (pair, cut-off) tasks")
    r.add_argument("--drug", help="only pairs for this drug")
    r.add_argument("--sample", type=int, metavar="N",
                   help="stratified random sample: N true warnings and N negative controls (fixed seed)")
    r.add_argument("--seed", type=int, default=7, help="seed for --sample")
    r.add_argument("--shard", metavar="K/N", help="run only every N-th task starting at task K (0-based), so N "
                                                 "processes with separate results folders can share the work")
    m = sub.add_parser("metrics", help="print sensitivity, false alarms, AUC and lead time")
    m.add_argument("methods", nargs="*", default=list(evaluate.METHODS))
    c = sub.add_parser("compare", help="added value of a method over the statistics baseline")
    c.add_argument("method", choices=evaluate.METHODS)
    c.add_argument("--baseline", default="stats", choices=evaluate.METHODS)
    g = sub.add_parser("guess", help="blinded runs: can the model still name the drug? (leak check)")
    g.add_argument("method", nargs="?", default="single_blind", choices=[m for m in evaluate.METHODS if m.endswith("_blind")])
    g.add_argument("--summary", action="store_true", help="only print the summary of results so far")
    v = sub.add_parser("revise", help="critique-and-revise on the stored multi runs (writes multi_revise; no new "
                                      "tool calls, and only runs where the Critic removed claims call the model)")
    v.add_argument("--limit", type=int, help="at most this many stored runs")
    v.add_argument("--summary", action="store_true", help="only print the summary of results so far")
    e = sub.add_parser("evidence", help="show the stored evidence for one run ID")
    e.add_argument("run_id")
    a = ap.parse_args()
    if a.cmd == "run":
        pairs = evaluate.sample_pairs(a.sample, a.seed) if a.sample else None
        shard = tuple(int(x) for x in a.shard.split("/")) if a.shard else None
        evaluate.run(a.method, tuple(a.months), a.limit, a.drug, pairs=pairs, shard=shard)
    elif a.cmd == "metrics":
        evaluate.print_metrics(a.methods)
    elif a.cmd == "compare":
        evaluate.print_compare(a.method, a.baseline)
    elif a.cmd == "guess":
        if not a.summary:
            guess.run(a.method)
        guess.print_summary(a.method)
    elif a.cmd == "revise":
        if not a.summary:
            evaluate.replay_revise(a.limit)
        print(json.dumps(evaluate.revise_summary(), indent=1))
    elif a.cmd == "evidence":
        print(json.dumps(evidence.all_for(a.run_id), indent=2))

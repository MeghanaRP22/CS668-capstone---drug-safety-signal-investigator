"""Rebuild finetune/train.jsonl from finetune/raw_calls.jsonl (the questions) and
finetune/train_readable.csv (the saved correct answers), if train.jsonl was lost.

Rules are the same as dsi.finetune_data:
  * Label / Data example  = the FIRST call of that agent in that run + the saved correct answer
  * Literature examples   = the calls whose answers were kept, matched in order by Qwen's answer
Run:  python scripts/rebuild_train.py
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

RAW = Path("finetune/raw_calls.jsonl")
CSV = Path("finetune/train_readable.csv")
OUT = Path("finetune/train.jsonl")


def main():
    groups = defaultdict(list)                        # (drug, event, as_of, agent) -> calls in order
    for line in RAW.open(encoding="utf-8"):
        r = json.loads(line)
        groups[(r["drug"], r["event"], r["as_of"], r["agent"])].append(r)

    rows = list(csv.DictReader(CSV.open(encoding="utf-8")))
    pointer = defaultdict(int)                        # next unused literature call per group
    out, problems = [], []
    for i, row in enumerate(rows, 1):
        key = (row["drug"], row["side_effect"], row["date"], row["agent"])
        calls = groups.get(key)
        if not calls:
            problems.append(f"row {i}: no recorded call for {key}")
            continue
        if row["agent"] in ("label", "data"):
            call = calls[0]
        else:
            call = None
            for j in range(pointer[key], len(calls)):
                a = calls[j].get("answer")
                if isinstance(a, dict) and json.dumps(a, ensure_ascii=False) == row["qwen_original_answer"]:
                    call, pointer[key] = calls[j], j + 1
                    break
            if call is None:
                problems.append(f"row {i}: literature call not matched for {key}")
                continue
        json.loads(row["saved_correct_answer"])      # must be valid JSON
        out.append({"messages": [{"role": "system", "content": call.get("system") or ""},
                                 {"role": "user", "content": call["prompt"]},
                                 {"role": "assistant", "content": row["saved_correct_answer"]}],
                    "meta": {"drug": row["drug"], "event": row["side_effect"], "as_of": row["date"],
                             "agent": row["agent"], "source": row["source"]}})

    if problems:
        print("NOT written - problems found:")
        for p in problems[:20]:
            print("  ", p)
        return
    with OUT.open("w", encoding="utf-8") as f:
        for e in out:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"Rebuilt {OUT}: {len(out)} examples (CSV rows: {len(rows)})")


if __name__ == "__main__":
    main()
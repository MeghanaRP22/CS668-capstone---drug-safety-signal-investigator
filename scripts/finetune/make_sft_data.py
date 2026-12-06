"""Turn recorded teacher runs into fine-tuning examples, keeping only runs that pass every check.

    uv run python scripts/finetune/make_sft_data.py results/finetune/teacher_s0 results/finetune/teacher_s1 ...
        [--out data/finetune/sft] [--tokenizer data/raw/qwen35_tokenizer]

Each folder holds a teacher run (single.jsonl and/or multi.jsonl) and its recorded model calls (trace.jsonl). The
evidence store is the one named by VERISIGNAL_EVIDENCE_DB (default data/evidence.sqlite).

A run is kept only if all of these hold (each check uses the run's own stored tool results):
  1. it finished without an error, and consulted the report data, the label and the literature;
  2. its verdict follows the label rule (agents/rules.py): "known" exactly when the label in force lists the event,
     "new signal" only with a statistical signal or at least one article;
  3. its verdict agrees with the reference set: a true association is "new signal" or (if labelled) "known";
     a negative control is "insufficient";
  4. its score agrees with its verdict: at least 0.5 for "new signal", below 0.5 for "insufficient";
  5. it has at least one claim, every claim cites evidence IDs that exist in the run, and every number in a claim
     appears in the evidence it cites (the Critic's number check).
Every model call of a kept run becomes one example (calls cut off at the length limit are dropped). Examples are
split into training and validation sets by drug (about 1 in 10 drugs held out), so no drug is in both.

With --tokenizer, each example is also rendered with the model's chat template, to check that the prompt and reply
split cleanly and to report lengths; the prompt length is compared with the token count Ollama recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verisignal import evidence  # noqa: E402
from verisignal.agents.multi import unmatched_numbers  # noqa: E402
from verisignal.agents.rules import allowed_verdicts  # noqa: E402
from sft_format import hf_message  # noqa: E402

SOURCES = {"report_counts", "label_at_cutoff", "search_literature"}
ROLES = (("You are a drug safety reviewer. Investigate", "single agent"), ("Write the final structured report", "report"),
         ("You are the Orchestrator", "orchestrator"), ("You are the Data agent", "data agent"),
         ("You are the Label agent", "label agent"), ("You are the Literature agent", "literature agent"),
         ("You are the Critic", "critic"), ("You are the Assessor", "assessor"))


def role_of(messages: list[dict]) -> str:
    system = next((m.get("content") or "" for m in messages if m["role"] == "system"), "")
    return next((name for prefix, name in ROLES if system.startswith(prefix)), "other")


def reject_reason(rec: dict) -> str | None:
    """Why a teacher run is not used for training, or None if it passes every check."""
    if rec.get("error"):
        return "run failed"
    ev = evidence.all_for(rec["run_id"])
    missing = SOURCES - {e["tool"] for e in ev}
    if missing:
        return "did not consult " + ", ".join(sorted(missing))
    rep = rec["report"]
    verdict, score = rep.get("verdict"), float(rep.get("score") or 0)
    allowed, _ = allowed_verdicts([e["result"] for e in ev])
    if verdict not in allowed:
        return "verdict breaks the label rule"
    if rec["positive"] and verdict == "insufficient":
        return "missed a true association"
    if not rec["positive"] and verdict != "insufficient":
        return f"called a negative control {verdict!r}"
    if (verdict == "new signal" and score < 0.5) or (verdict == "insufficient" and score >= 0.5):
        return "score disagrees with verdict"
    claims = rep.get("claims") or []
    if not claims:
        return "no claims"
    by_id = {e["eid"]: e for e in ev}
    for c in claims:
        ids = [i.strip("[] ") for i in c.get("evidence_ids") or []]
        if not ids or any(i not in by_id for i in ids):
            return "claim cites a missing evidence ID"
        if unmatched_numbers(c["text"], json.dumps([by_id[i]["result"] for i in ids])):
            return "claim states a number not in its evidence"
    return None


def held_out(drug: str) -> bool:
    return int(hashlib.md5(drug.lower().encode()).hexdigest(), 16) % 10 == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "finetune" / "sft")
    ap.add_argument("--tokenizer", type=Path, help="check rendering with this tokenizer folder")
    ap.add_argument("--max-len", type=int, default=8192)
    a = ap.parse_args()

    latest, calls = {}, defaultdict(list)
    for folder in a.folders:
        for method in ("single", "multi"):
            p = folder / f"{method}.jsonl"
            if p.exists():
                for line in p.read_text().splitlines():  # latest successful attempt per task (a failure only if none)
                    r = json.loads(line)
                    k = (method, r["pair"], r["months"])
                    if k not in latest or not r.get("error") or latest[k].get("error"):
                        latest[k] = r
        if (folder / "trace.jsonl").exists():
            for line in (folder / "trace.jsonl").read_text().splitlines():
                c = json.loads(line)
                calls[c["run"]].append(c)
    runs = {r["run_id"]: r for r in latest.values()}

    reasons, kept = Counter(), []
    for run_id, rec in runs.items():
        why = reject_reason(rec)
        reasons[(rec["method"], why or "kept")] += 1
        if why is None:
            kept.append(rec)

    examples, cut = [], 0
    for rec in kept:
        for c in calls.get(rec["run_id"], []):
            if c.get("done_reason") != "stop":
                cut += 1
                continue
            examples.append({
                "messages": [hf_message(m) for m in c["messages"]], "tools": c.get("tools") or None,
                "response": hf_message(c["message"]), "json_reply": bool(c.get("format")),
                "role": role_of(c["messages"]), "method": rec["method"], "run": rec["run_id"], "drug": rec["drug"],
                "event": rec["event"], "positive": rec["positive"], "verdict": rec["report"]["verdict"],
                "teacher": c.get("model"), "ollama_prompt_tokens": c.get("prompt_tokens"),
                "split": "val" if held_out(rec["drug"]) else "train"})

    print("Teacher runs:")
    for (method, why), n in sorted(reasons.items()):
        print(f"  {method:7} {why:45} {n}")
    v = Counter((r["method"], r["report"]["verdict"], r["positive"]) for r in kept)
    print("Kept runs by verdict: " + ", ".join(f"{m} {verd} ({'pos' if p else 'neg'}) {n}" for (m, verd, p), n in sorted(v.items())))
    print(f"Examples: {len(examples)} from {len(kept)} runs ({cut} calls cut off at the length limit dropped)")
    print("  by role: " + ", ".join(f"{k} {n}" for k, n in Counter(e["role"] for e in examples).most_common()))
    print("  by split: " + ", ".join(f"{k} {n}" for k, n in Counter(e["split"] for e in examples).items()))
    missing = [r["run_id"] for r in kept if not calls.get(r["run_id"])]
    if missing:
        print(f"  WARNING: {len(missing)} kept runs have no recorded calls (was VERISIGNAL_TRACE set?)")

    if a.tokenizer:
        from transformers import AutoTokenizer
        from sft_format import render
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        lens, bad, match, compared = [], 0, 0, 0
        for e in examples:
            try:
                prompt, reply = render(tok, e)
            except ValueError:
                bad += 1
                continue
            n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
            lens.append(n_prompt + len(tok(reply, add_special_tokens=False)["input_ids"]))
            if e["ollama_prompt_tokens"]:
                compared += 1
                match += n_prompt == e["ollama_prompt_tokens"]
        print(f"Template check: {bad} examples failed to split; lengths max {max(lens, default=0)}, "
              f"mean {sum(lens) // max(len(lens), 1)}, over {a.max_len}: {sum(n > a.max_len for n in lens)}; "
              f"prompt length equals Ollama's count in {match}/{compared}")

    a.out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        with (a.out / f"{split}.jsonl").open("w") as f:
            for e in examples:
                if e["split"] == split:
                    f.write(json.dumps(e) + "\n")
    summary = {"runs": {f"{m}: {w}": n for (m, w), n in reasons.items()}, "examples": len(examples),
               "kept_runs": len(kept), "by_role": Counter(e["role"] for e in examples),
               "by_split": Counter(e["split"] for e in examples), "drugs_held_out": sorted({e["drug"] for e in examples if e["split"] == "val"})}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {a.out}/train.jsonl, val.jsonl, summary.json")


if __name__ == "__main__":
    main()

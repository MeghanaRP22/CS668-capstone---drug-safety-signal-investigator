"""Run every method on the same Harpaz pairs and cut-offs, and compute the metrics.

Results go to results/<method>.jsonl, one line per (pair, cut-off). Runs resume where they stopped.
"""
from __future__ import annotations

import asyncio
import json
import time
import traceback
from collections import Counter, defaultdict
from datetime import date

from . import blinding, openfda, reference, stats, trace
from .config import CUTOFF_MONTHS, DATE_MODE, MODEL, OLLAMA_URL, RESULTS_DIR

# *_blind: the same agent with the drug's name replaced by a code everywhere (see blinding.py).
# multi_guard: the multi-agent system plus the specialist number check (see agents/multi.py, build_graph).
# multi_rule: the multi-agent system plus the verdict rule (agents/rules.py).
# multi_revise: the multi-agent system plus critique-and-revise (agents/multi.py); `verisignal revise` makes it from
#   stored multi runs instead of running them again (replay_revise below).
METHODS = ("stats", "no_tools", "single", "multi", "single_blind", "multi_blind", "multi_guard", "multi_rule",
           "multi_revise")


def _path(method: str):
    return RESULTS_DIR / f"{method}.jsonl"


def _done(method: str) -> set[tuple[str, int]]:
    p = _path(method)
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if not r.get("error"):
            out.add((r["pair"], r["months"]))
    return out


def check_ollama(model: str = MODEL) -> None:
    """Stop at once with a clear message if Ollama is not running or does not have the model. Otherwise every task
    would fail in a fraction of a second (as error records that are retried next time) and the run would look done."""
    import httpx
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10).json()
    except (httpx.HTTPError, ValueError) as e:
        raise SystemExit(f"Ollama is not running at {OLLAMA_URL} ({type(e).__name__}). Start it first "
                         "(notebook cell 2, or scripts/nrp_setup.sh), then run this again.")
    names = {m.get("name") for m in tags.get("models", [])}
    if model not in names and f"{model}:latest" not in names:
        raise SystemExit(f"Ollama is running but has no model '{model}'. Pull or create it first.")


def _stats_one(pair: reference.Pair, cutoff: date) -> dict:
    counts = openfda.two_by_two(cutoff, pair.drug, reference.terms_for(pair.event))
    s = stats.disproportionality(**counts)
    # Ranking score for the AUC: the ROR lower bound, or 0 when no report names the pair (the corrected ROR of an
    # empty cell is not evidence and would otherwise rank some zero-report pairs above real signals).
    score = s["ror_lo"] if counts["a"] > 0 else 0.0
    return {"flagged": stats.ror_flag(counts), "score": score, "evans": stats.evans_flag(counts), **counts,
            **{k: round(v, 4) for k, v in s.items()}}


async def _llm_one(method: str, pair: reference.Pair, cutoff: date, run_id: str) -> dict:
    from .agents.multi import multi_agent
    from .agents.single import no_tools, single_agent
    if method.endswith("_blind"):
        fn = {"single_blind": single_agent, "multi_blind": multi_agent}[method]
        code = blinding.code_for(run_id)
        out = {"blind_code": code, **await fn(code, pair.event, cutoff, run_id, real_drug=pair.drug)}
    else:
        from functools import partial
        fn = {"no_tools": no_tools, "single": single_agent, "multi": multi_agent,
              "multi_guard": partial(multi_agent, guard=True), "multi_rule": partial(multi_agent, rule=True),
              "multi_revise": partial(multi_agent, revise=True)}[method]
        out = await fn(pair.drug, pair.event, cutoff, run_id)
    rep = out["report"]
    return {"flagged": rep["verdict"] == "new signal", "score": rep["score"], **out}


def sample_pairs(n_per_class: int, seed: int = 7) -> list[str]:
    """A stratified random sample: n true warnings and n negative controls, interleaved (positive, negative, ...),
    so a run stopped early still holds a balanced sample. The seed makes the sample reproducible."""
    import random
    rng = random.Random(seed)
    pairs = reference.load_pairs()
    pos = rng.sample([p.key for p in pairs if p.positive], n_per_class)
    neg = rng.sample([p.key for p in pairs if not p.positive], n_per_class)
    return [k for two in zip(pos, neg) for k in two]


def run(method: str, months: tuple[int, ...] = CUTOFF_MONTHS, limit: int | None = None,
        drug: str | None = None, verbose: bool = True, pairs: list[str] | None = None,
        shard: tuple[int, int] | None = None) -> None:
    """shard=(k, n): only every n-th task starting at task k, so n processes (each with its own results folder)
    can split one task list between them."""
    done = _done(method)
    todo = [(p, m, t) for p, m, t in reference.tasks(months)
            if (p.key, m) not in done and (drug is None or p.drug.lower() == drug.lower())
            and (pairs is None or p.key in pairs)]
    if pairs is not None:  # keep the sample's interleaved order
        todo.sort(key=lambda x: (pairs.index(x[0].key), x[1]))
    if shard:
        all_tasks = [(p.key, m) for p, m, _ in reference.tasks(months)]  # fixed split, whatever is already done
        mine = set(all_tasks[shard[0]::shard[1]])
        todo = [x for x in todo if (x[0].key, x[1]) in mine]
    if limit:
        todo = todo[:limit]
    print(f"{method}: {len(todo)} to run ({len(done)} already done)", flush=True)
    if todo and method != "stats":
        check_ollama()
    with _path(method).open("a") as f:
        for i, (pair, m, cutoff) in enumerate(todo, 1):
            run_id = f"{method}|{pair.key}|{m}|{int(time.time())}"
            rec = {"method": method, "pair": pair.key, "drug": pair.drug, "event": pair.event,
                   "positive": pair.positive, "months": m, "cutoff": cutoff.isoformat(), "run_id": run_id,
                   "model": None if method == "stats" else MODEL, "date_mode": DATE_MODE}
            t0 = time.time()
            trace.CURRENT_RUN.set(run_id)  # labels this run's model calls when they are being recorded
            try:
                res = _stats_one(pair, cutoff) if method == "stats" else asyncio.run(_llm_one(method, pair, cutoff, run_id))
                rec |= res
            except Exception as e:  # keep going; failed runs are retried next time
                rec["error"] = f"{type(e).__name__}: {e}"
                if verbose:
                    traceback.print_exc()
            rec["seconds"] = round(time.time() - t0, 1)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            if verbose:
                tag = "ERROR" if rec.get("error") else ("FLAG" if rec["flagged"] else "-")
                print(f"[{i}/{len(todo)}] {pair.drug} / {pair.event} ({'pos' if pair.positive else 'neg'}) "
                      f"T-{m}mo: {tag} score={rec.get('score')} {rec['seconds']}s", flush=True)


def replay_revise(limit: int | None = None, verbose: bool = True) -> None:
    """Critique-and-revise on the stored multi runs (agents/multi.py, revise_stored): writes results/multi_revise.jsonl
    from results/multi.jsonl, re-using each run's draft, evidence and first Critic pass, so the comparison with multi
    is paired on the same drafts. Only runs in which the Critic removed claims call the model; the others are copied
    unchanged. The model must be the one that made the stored runs. Resumes where it stopped."""
    from .agents.multi import revise_stored
    done = _done("multi_revise")
    todo = [r for r in load("multi") if (r["pair"], r["months"]) not in done]
    other = {r.get("model") for r in todo} - {MODEL}
    if other:
        raise SystemExit(f"The stored multi runs were made with {sorted(other)}, but the model now is {MODEL}. "
                         "Set VERISIGNAL_MODEL to the model of the stored runs.")
    if limit:
        todo = todo[:limit]
    print(f"multi_revise (from stored multi runs): {len(todo)} to do, "
          f"{sum(bool(r.get('removed_claims')) for r in todo)} need revision ({len(done)} already done)", flush=True)
    if any(r.get("removed_claims") for r in todo):
        check_ollama()
    with _path("multi_revise").open("a") as f:
        for i, src in enumerate(todo, 1):
            rec = {**src, "method": "multi_revise", "revised_from": "multi"}
            t0 = time.time()
            trace.CURRENT_RUN.set(src["run_id"])
            try:
                rec |= asyncio.run(revise_stored(src))
            except Exception as e:  # keep going; failed runs are retried next time
                rec["error"] = f"{type(e).__name__}: {e}"
                if verbose:
                    traceback.print_exc()
            rec["revise_seconds"] = round(time.time() - t0, 1)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            if verbose and src.get("removed_claims"):
                tag = "ERROR" if rec.get("error") else (
                    f"{src['report']['verdict']} -> {rec['report']['verdict']}, {len(rec['revisions'])} round(s), "
                    f"{sum(len(g['accepted']) for g in rec['revisions'])} repair(s) passed")
                print(f"[{i}/{len(todo)}] {src['drug']} / {src['event']} ({'pos' if src['positive'] else 'neg'}): "
                      f"{tag} {rec['revise_seconds']}s", flush=True)


def revise_summary() -> dict:
    """What critique-and-revise changed, against the multi runs it started from."""
    base = {(r["pair"], r["months"]): r for r in load("multi")}
    rows = [r for r in load("multi_revise") if (r["pair"], r["months"]) in base]
    rev = [r for r in rows if r.get("revisions")]
    b = lambda r: base[(r["pair"], r["months"])]
    right = lambda r: r["flagged"] == r["positive"]
    return {
        "runs": len(rows), "runs_with_claims_removed": len(rev),
        "rounds": dict(sorted(Counter(len(r["revisions"]) for r in rev).items())),
        "claims_removed_by_critic": sum(len(r.get("removed_claims") or []) for r in rev),
        "repairs_proposed": sum(len(g["proposed"]) for r in rev for g in r["revisions"]),
        "repairs_passed_critic": sum(len(g["accepted"]) for r in rev for g in r["revisions"]),
        "runs_with_a_repair": sum(any(g["accepted"] for g in r["revisions"]) for r in rev),
        "verdict_changed": sum(r["report"]["verdict"] != b(r)["report"]["verdict"] for r in rev),
        "now_right": sum(right(r) and not right(b(r)) for r in rev),
        "now_wrong": sum(not right(r) and right(b(r)) for r in rev),
    }


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def load(method: str) -> list[dict]:
    p = _path(method)
    if not p.exists():
        return []
    latest = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        if not r.get("error"):
            latest[(r["pair"], r["months"])] = r
    return list(latest.values())


def metrics(method: str) -> dict:
    rows = load(method)
    by_m = defaultdict(list)
    for r in rows:
        by_m[r["months"]].append(r)
    out = {"method": method, "cutoffs": {}}
    for m in sorted(by_m, reverse=True):
        rs = by_m[m]
        pos = [r for r in rs if r["positive"]]
        neg = [r for r in rs if not r["positive"]]
        out["cutoffs"][m] = {
            "n_pos": len(pos), "n_neg": len(neg),
            "sensitivity": sum(r["flagged"] for r in pos) / len(pos) if pos else None,
            "false_alarm_rate": sum(r["flagged"] for r in neg) / len(neg) if neg else None,
            "auc": _auc([r["score"] for r in pos], [r["score"] for r in neg]),
        }
    # Lead time: months between the earliest cut-off at which a true warning is flagged and its label change.
    # Each pair counts once, at its first flag, so repeated alerts at later cut-offs add nothing.
    first = defaultdict(int)
    for r in rows:
        if r["positive"] and r["flagged"]:
            first[r["pair"]] = max(first[r["pair"]], r["months"])
    pos_pairs = {r["pair"] for r in rows if r["positive"]}
    if pos_pairs:
        leads = [first.get(p, 0) for p in pos_pairs]
        out["mean_lead_months"] = sum(leads) / len(leads)
        out["caught_at_any_cutoff"] = sum(1 for x in leads if x) / len(leads)
    return out


def compare(method: str, baseline: str = "stats") -> dict:
    """Added early-warning value of a method over the baseline, on the (pair, cut-off) tasks both have results for.

    Per cut-off: true warnings caught by both, by the method only, by the baseline only, and negative controls
    flagged by one but not the other. Across cut-offs: for each true warning, whether the method's first flag comes
    earlier, later or at the same cut-off as the baseline's (no flag counts as 0 months).
    """
    a = {(r["pair"], r["months"]): r for r in load(method)}
    b = {(r["pair"], r["months"]): r for r in load(baseline)}
    keys = a.keys() & b.keys()
    out = {"method": method, "baseline": baseline, "cutoffs": {}}
    for m in sorted({k[1] for k in keys}, reverse=True):
        pos = [k for k in keys if k[1] == m and a[k]["positive"]]
        neg = [k for k in keys if k[1] == m and not a[k]["positive"]]
        out["cutoffs"][m] = {
            "n_pos": len(pos), "n_neg": len(neg),
            "caught_by_both": sum(a[k]["flagged"] and b[k]["flagged"] for k in pos),
            "caught_only_by_method": sum(a[k]["flagged"] and not b[k]["flagged"] for k in pos),
            "caught_only_by_baseline": sum(b[k]["flagged"] and not a[k]["flagged"] for k in pos),
            "false_alarms_only_method": sum(a[k]["flagged"] and not b[k]["flagged"] for k in neg),
            "false_alarms_only_baseline": sum(b[k]["flagged"] and not a[k]["flagged"] for k in neg),
        }
    cutoffs = {k[1] for k in keys}
    pairs = {k[0] for k in keys if a[k]["positive"] and all((k[0], m) in keys for m in cutoffs)}

    def first_flag(rows, pair):
        return max((m for m in cutoffs if rows[(pair, m)]["flagged"]), default=0)

    diffs = [first_flag(a, p) - first_flag(b, p) for p in pairs]
    out["first_flag"] = {"n_pos": len(pairs), "earlier": sum(d > 0 for d in diffs),
                         "later": sum(d < 0 for d in diffs), "same": sum(d == 0 for d in diffs)}
    return out


def print_compare(method: str, baseline: str = "stats") -> None:
    c = compare(method, baseline)
    print(f"{method} vs {baseline} (same pairs and cut-offs)")
    print(f"{'T-':>4} {'n+':>4} {'both':>5} {'only ' + method:>12} {'only ' + baseline:>12} "
          f"{'false+ only ' + method:>20} {'false+ only ' + baseline:>20}")
    for m, x in c["cutoffs"].items():
        print(f"{m:>4} {x['n_pos']:>4} {x['caught_by_both']:>5} {x['caught_only_by_method']:>12} "
              f"{x['caught_only_by_baseline']:>12} {x['false_alarms_only_method']:>20} "
              f"{x['false_alarms_only_baseline']:>20}")
    f = c["first_flag"]
    print(f"first flag on {f['n_pos']} true warnings: {method} earlier {f['earlier']}, later {f['later']}, "
          f"same {f['same']}")


def print_metrics(methods=METHODS) -> None:
    print(f"{'method':12} {'T-':>4} {'n+':>4} {'n-':>4} {'sens':>6} {'false+':>7} {'AUC':>6}")
    for meth in methods:
        mt = metrics(meth)
        for m, c in mt["cutoffs"].items():
            f = lambda x: "  -  " if x is None else f"{x:.2f}"
            print(f"{meth:12} {m:>4} {c['n_pos']:>4} {c['n_neg']:>4} {f(c['sensitivity']):>6} "
                  f"{f(c['false_alarm_rate']):>7} {f(c['auc']):>6}")
        if "mean_lead_months" in mt:
            print(f"{meth:12} mean lead time {mt['mean_lead_months']:.1f} months; "
                  f"caught at any cut-off {mt['caught_at_any_cutoff']:.0%}")

"""Evaluation statistics: confidence intervals, paired significance tests, power and citation checks.

    uv run --with scipy python scripts/draft2_analysis.py
"""
from __future__ import annotations

import json
import math
import random
import re
from collections import defaultdict

import numpy as np
from scipy import stats as st

from verisignal import evaluate, evidence
from verisignal.agents.multi import unmatched_numbers
from verisignal.agents.rules import apply_verdict_rule

CUTOFFS = (24, 12, 6)
ALL = ("stats", "no_tools", "single", "single_blind", "multi", "multi_noverify", "multi_blind", "multi_guard",
       "multi_rule")


# ---------- basic intervals ----------
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


# ---------- DeLong (fast version of Sun and Xu 2014, handles ties with midranks) ----------
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(pos: np.ndarray, neg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """pos, neg: arrays of shape (k methods, n). Returns AUCs (k,) and their covariance (k, k)."""
    k, m = pos.shape
    n = neg.shape[1]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(np.concatenate([pos[i], neg[i]])) for i in range(k)])
    auc = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return auc, cov


def auc_ci(pos, neg):
    auc, cov = delong(np.array([pos]), np.array([neg]))
    se = math.sqrt(cov[0, 0])
    return auc[0], max(0.0, auc[0] - 1.96 * se), min(1.0, auc[0] + 1.96 * se)  # normal approximation, kept in [0, 1]


def delong_paired(pa, na, pb, nb):
    auc, cov = delong(np.array([pa, pb]), np.array([na, nb]))
    diff = auc[0] - auc[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    se = math.sqrt(var) if var > 0 else float("nan")
    z = diff / se
    return diff, diff - 1.96 * se, diff + 1.96 * se, 2 * st.norm.sf(abs(z))


def mcnemar_exact(a_flags, b_flags):
    """Exact McNemar test on paired yes/no decisions. Returns (only a, only b, p)."""
    only_a = sum(x and not y for x, y in zip(a_flags, b_flags))
    only_b = sum(y and not x for x, y in zip(a_flags, b_flags))
    n = only_a + only_b
    p = 1.0 if n == 0 else st.binomtest(only_a, n, 0.5).pvalue
    return only_a, only_b, p


def holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


# ---------- data ----------
def load(method: str) -> list[dict]:
    """evaluate.load, plus derived arms: "<multi>_noverify" scores the same multi-agent runs from the draft report,
    before the verifier removed anything (logged as score_before_critic and verdict_before_critic)."""
    if method.endswith("_rule") and not evaluate.load(method):
        # The verdict rule is the last step of a run and reads only the run's own tool results, so applying it to
        # stored runs of the base method gives exactly what runs with the rule switched on would produce.
        out = []
        for r in evaluate.load(method.removesuffix("_rule")):
            rep, fix = apply_verdict_rule(r["report"], [e["result"] for e in evidence.all_for(r["run_id"])])
            out.append({**r, "report": {**rep, "verdict_rule": fix}, "flagged": rep["verdict"] == "new signal"})
        return out
    if method.endswith("_noverify"):
        out = []
        for r in evaluate.load(method.removesuffix("_noverify")):
            rep = r["report"]
            if "verdict_before_critic" not in rep:
                return []  # runs made before this field was logged
            out.append({**r, "score": rep["score_before_critic"], "flagged": rep["verdict_before_critic"] == "new signal"})
        return out
    return evaluate.load(method)


# Only methods with every (pair, cut-off) task done: partial runs would bias every comparison.
METHODS = [m for m in ALL if len(load(m)) == 411]


def rows_by(method: str) -> dict[tuple[str, int], dict]:
    return {(r["pair"], r["months"]): r for r in load(method)}


def split(rows: dict, keys: list) -> tuple[list[float], list[float]]:
    return ([rows[k]["score"] for k in keys if rows[k]["positive"]],
            [rows[k]["score"] for k in keys if not rows[k]["positive"]])


def _rank_auc(pos, neg) -> float:
    """Mann-Whitney AUC from midranks: the same value as evaluate._auc (ties count one half), but fast."""
    r = st.rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def drug_bootstrap_diff(ra, rb, keys, n_boot=2000, seed=7):
    """95% interval for the AUC difference, resampling drugs (pairs share drugs, so they are not independent)."""
    by_drug = defaultdict(list)
    for k in keys:
        by_drug[ra[k]["drug"]].append(k)
    drugs = sorted(by_drug)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        sample = [k for d in (rng.choice(drugs) for _ in drugs) for k in by_drug[d]]
        pa, na = split(ra, sample)
        pb, nb = split(rb, sample)
        if not pa or not na:
            continue
        diffs.append(_rank_auc(pa, na) - _rank_auc(pb, nb))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


# ---------- 1. per-method table ----------
def method_table():
    out = []
    for m in METHODS:
        r = rows_by(m)
        for c in CUTOFFS:
            keys = [k for k in r if k[1] == c]
            pos = [r[k] for k in keys if r[k]["positive"]]
            neg = [r[k] for k in keys if not r[k]["positive"]]
            tp, fp = sum(x["flagged"] for x in pos), sum(x["flagged"] for x in neg)
            a, lo, hi = auc_ci([x["score"] for x in pos], [x["score"] for x in neg])
            out.append(dict(method=m, months=c, n_pos=len(pos), n_neg=len(neg), tp=tp, fp=fp,
                            sens=tp / len(pos), sens_ci=wilson(tp, len(pos)),
                            far=fp / len(neg), far_ci=wilson(fp, len(neg)), auc=a, auc_ci=(lo, hi)))
    return out


# ---------- 2. paired comparisons ----------
COMPARISONS = [("single", "stats", "Does the agent add to statistics?"),
               ("single_blind", "single", "Does hiding the drug name change the agent? (memorization)"),
               ("no_tools", "stats", "Can the model alone match statistics? (memorization)"),
               ("single", "no_tools", "Does evidence add to the model alone?"),
               ("multi", "multi_noverify", "Does the verifier help? (primary, H1b)"),
               ("multi", "single", "Does the multi-agent system beat one agent?"),
               ("multi_blind", "multi", "Does hiding the drug name change the multi-agent system?"),
               ("multi", "stats", "Does the multi-agent system add to statistics?")]


def comparisons():
    out = []
    for a, b, q in COMPARISONS:
        if a not in METHODS or b not in METHODS:
            continue
        ra, rb = rows_by(a), rows_by(b)
        for c in CUTOFFS:
            keys = sorted(k for k in ra.keys() & rb.keys() if k[1] == c)
            if len(keys) < 20:
                continue
            pa, na = split(ra, keys)
            pb, nb = split(rb, keys)
            d, lo, hi, p = delong_paired(pa, na, pb, nb)
            blo, bhi = drug_bootstrap_diff(ra, rb, keys)
            posk = [k for k in keys if ra[k]["positive"]]
            negk = [k for k in keys if not ra[k]["positive"]]
            s_a, s_b, p_sens = mcnemar_exact([ra[k]["flagged"] for k in posk], [rb[k]["flagged"] for k in posk])
            f_a, f_b, p_far = mcnemar_exact([ra[k]["flagged"] for k in negk], [rb[k]["flagged"] for k in negk])
            rho = st.spearmanr([ra[k]["score"] for k in keys], [rb[k]["score"] for k in keys]).statistic
            out.append(dict(a=a, b=b, question=q, months=c, n=len(keys), d_auc=d, ci=(lo, hi), drug_ci=(blo, bhi),
                            p_auc=p, sens_only_a=s_a, sens_only_b=s_b, p_sens=p_sens,
                            far_only_a=f_a, far_only_b=f_b, p_far=p_far, spearman=rho))
    adj = holm([x["p_auc"] for x in out])
    for x, p in zip(out, adj):
        x["p_auc_holm"] = p
    return out


# ---------- 3. lead time ----------
def lead_times():
    out = {}
    for m in METHODS:
        rows = load(m)
        first = defaultdict(int)
        for r in rows:
            if r["positive"] and r["flagged"]:
                first[r["pair"]] = max(first[r["pair"]], r["months"])
        leads = [first.get(p, 0) for p in {r["pair"] for r in rows if r["positive"]}]
        out[m] = (sum(leads) / len(leads), sum(1 for x in leads if x) / len(leads))
    paired = {}
    for a, b, _ in COMPARISONS:
        if a in METHODS and b in METHODS:
            ra, rb = load(a), load(b)

            def first(rows):
                f = defaultdict(int)
                for r in rows:
                    if r["positive"] and r["flagged"]:
                        f[r["pair"]] = max(f[r["pair"]], r["months"])
                return f
            fa, fb = first(ra), first(rb)
            pairs = sorted({r["pair"] for r in ra if r["positive"]} & {r["pair"] for r in rb if r["positive"]})
            d = [fa.get(p, 0) - fb.get(p, 0) for p in pairs]
            nz = [x for x in d if x]
            p = st.wilcoxon(nz).pvalue if len(nz) >= 5 else float("nan")
            paired[(a, b)] = dict(n=len(pairs), earlier=sum(x > 0 for x in d), later=sum(x < 0 for x in d),
                                  same=sum(x == 0 for x in d), p=p)
    return out, paired


# ---------- 4. power ----------
def hanley_mcneil_se(auc: float, n1: int, n2: int) -> float:
    q1, q2 = auc / (2 - auc), 2 * auc * auc / (1 + auc)
    return math.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n2 - 1) * (q2 - auc ** 2)) / (n1 * n2))


def power_table(observed_r: float | None):
    n1, n2 = 62, 75
    out = {"auc_ci_halfwidth": {a: 1.96 * hanley_mcneil_se(a, n1, n2) for a in (0.70, 0.75, 0.80)}}
    za, zb = st.norm.ppf(0.975), st.norm.ppf(0.80)
    se = hanley_mcneil_se(0.75, n1, n2)
    out["mdd_auc"] = {r: (za + zb) * math.sqrt(2 * se ** 2 * (1 - r)) for r in (0.3, 0.5, 0.7)}
    if observed_r is not None:
        out["mdd_auc_observed_r"] = (observed_r, (za + zb) * math.sqrt(2 * se ** 2 * (1 - observed_r)))
    # McNemar on 62 positives: smallest sensitivity difference detectable with 80% power, for a given share of
    # discordant pairs (the share where exactly one method flags the pair).
    mdd = {}
    for disc in (0.10, 0.20, 0.30):
        for diff in np.arange(0.01, disc + 1e-9, 0.005):
            # normal approximation (Connor 1987)
            num = za * math.sqrt(disc) + zb * math.sqrt(disc - diff ** 2)
            if n1 * diff ** 2 >= num ** 2:
                mdd[disc] = float(diff)
                break
        else:
            mdd[disc] = None
    out["mdd_sensitivity"] = mdd
    return out


# ---------- 5. citation check (deterministic part of the verifier, applied after the fact) ----------
def derivable(results: list[dict]) -> set[float]:
    """Numbers a claim may correctly derive from cited evidence by simple arithmetic: totals over any run of
    consecutive years in a report trend, and sums of cells of the 2x2 table."""
    vals: set[float] = set()
    for res in results:
        per_year = res.get("reports_per_year")
        if isinstance(per_year, dict):
            ys = [per_year[k] for k in sorted(per_year)]
            for i in range(len(ys)):
                for j in range(i + 1, len(ys) + 1):
                    vals.add(float(sum(ys[i:j])))
        if all(k in res for k in "abcd"):
            a, b, c, d = (res[k] for k in "abcd")
            vals |= {float(x) for x in (a + b, a + c, b + d, c + d, a + b + c + d)}
    return vals


def citation_check(method: str):
    """Deterministic part of the verifier, applied after the fact to a method's final claims."""
    claims = invalid = numbers_bad = derived_ok = not_derivable = reports_bad = reports = 0
    for r in evaluate.load(method):
        cs = (r.get("report") or {}).get("claims") or []
        reports += 1
        bad_here = False
        for c in cs:
            claims += 1
            items = [evidence.get(r["run_id"], e) for e in c.get("evidence_ids", [])]
            items = [i for i in items if i]
            if not items:
                invalid += 1
                bad_here = True
                continue
            results = [i["result"] for i in items]
            bad = unmatched_numbers(c["text"], json.dumps(results))
            if bad:
                numbers_bad += 1
                ok = derivable(results)
                if all(float(x) in ok for x in bad):
                    derived_ok += 1          # e.g. a correct total of yearly counts
                else:
                    not_derivable += 1       # e.g. a wrong total, or a statistic no tool returned
                    bad_here = True
        reports_bad += bad_here
    return dict(method=method, reports=reports, claims=claims, invalid_ids=invalid, unmatched_numbers=numbers_bad,
                derived_ok=derived_ok, not_derivable=not_derivable, reports_with_failure=reports_bad)


def fmt_ci(ci, nd=2):
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


NAMES = {"stats": "Statistics (ROR)", "no_tools": "Model alone", "single": "Single agent",
         "multi_noverify": "Multi-agent, no verifier",
         "single_blind": "Single agent, blinded", "multi": "Multi-agent", "multi_blind": "Multi-agent, blinded"}


def main():
    mt = method_table()
    print("== 1. Per method and cut-off (95% CIs: Wilson for rates, DeLong for AUC)")
    for x in mt:
        print(f"{x['method']:13} T-{x['months']:<2} sens {x['sens']:.2f} {fmt_ci(x['sens_ci'])}  "
              f"false+ {x['far']:.2f} {fmt_ci(x['far_ci'])}  AUC {x['auc']:.3f} {fmt_ci(x['auc_ci'], 3)}")

    cp = comparisons()
    print("\n== 2. Paired comparisons (A minus B, same pairs). DeLong p, Holm-adjusted across all rows; drug bootstrap CI")
    for x in cp:
        print(f"{x['a']} vs {x['b']} T-{x['months']}: dAUC {x['d_auc']:+.3f} {fmt_ci(x['ci'], 3)} drug-boot "
              f"{fmt_ci(x['drug_ci'], 3)} p={x['p_auc']:.3f} holm={x['p_auc_holm']:.3f} | true warnings caught only "
              f"by A {x['sens_only_a']}, only by B {x['sens_only_b']} (McNemar p={x['p_sens']:.3f}) | false alarms "
              f"only A {x['far_only_a']}, only B {x['far_only_b']} (p={x['p_far']:.3f}) | Spearman {x['spearman']:.2f}")

    lt, ltp = lead_times()
    print("\n== 3. Lead time (each true warning counted once, at its earliest flag; unflagged = 0)")
    for m, (mean, any_) in lt.items():
        print(f"{m:13} mean {mean:.1f} months; caught at any cut-off {any_:.0%}")
    for (x, y), v in ltp.items():
        print(f"{x} vs {y}: earlier {v['earlier']}, later {v['later']}, same {v['same']} of {v['n']} "
              f"(Wilcoxon p={v['p']:.3f})")

    rs = [x["spearman"] for x in cp if (x["a"], x["b"]) == ("single", "stats")]
    pw = power_table(float(np.mean(rs)) if rs else None)
    print("\n== 4. Power (62 true warnings, 75 negative controls per cut-off)")
    for auc, h in pw["auc_ci_halfwidth"].items():
        print(f"AUC {auc:.2f}: 95% CI about +/-{h:.3f} (Hanley-McNeil)")
    for r, d in pw["mdd_auc"].items():
        print(f"paired AUC difference detectable with 80% power at score correlation {r}: {d:.3f}")
    if "mdd_auc_observed_r" in pw:
        r, d = pw["mdd_auc_observed_r"]
        print(f"  at the observed single-vs-statistics Spearman correlation {r:.2f}: {d:.3f}")
    for disc, d in pw["mdd_sensitivity"].items():
        print(f"sensitivity difference detectable (McNemar, 80% power) if {disc:.0%} of positives are discordant: "
              f"{d if d is None else round(d, 3)}")

    print("\n== 5. Citation check after the fact (deterministic part of the verifier)")
    cc = [citation_check(m) for m in METHODS if m in ("single", "single_blind", "multi", "multi_blind")]
    for x in cc:
        print(f"{x['method']}: {x['claims']} claims in {x['reports']} reports. Cite no valid evidence ID: "
              f"{x['invalid_ids']} ({x['invalid_ids'] / x['claims']:.1%}). Number not in cited evidence: "
              f"{x['unmatched_numbers']} ({x['unmatched_numbers'] / x['claims']:.1%}), of which correctly derived "
              f"by arithmetic {x['derived_ok']} and not derivable {x['not_derivable']} "
              f"({x['not_derivable'] / x['claims']:.1%} of claims). Reports with at least one invalid or "
              f"non-derivable claim: {x['reports_with_failure']} ({x['reports_with_failure'] / x['reports']:.1%})")

    pilot()
    pilot(full=True)



# ---------- 6. multi-agent pilot: the stratified sample run so far ----------
E_ID = re.compile(r"\bE\d+\b")


def _num_close(x: float, text: str) -> bool:
    """True if the number x appears in text, allowing for rounding as written."""
    for raw in re.findall(r"(?<![A-Za-z\d.])\d+(?:,\d{3})*(?:\.\d+)?", text):
        v = float(raw.replace(",", ""))
        dec = len(raw.split(".")[1]) if "." in raw else 0
        if abs(v - x) <= 0.5 * 10 ** -dec + 1e-9 or (x and abs(v - x) / abs(x) < 0.01):
            return True
    return False


def pilot(full: bool = False):
    # The pilot is the stratified sample (30 + 30 pairs, seed 7) at 12 months; later full runs add other tasks,
    # which are left out here so every arm is compared on exactly the same tasks. full=True uses every pair at
    # 12 months instead (all 137 once the full runs finish); arms run only on the sample drop out automatically.
    sample = set(evaluate.sample_pairs(30, seed=7))
    rows = {(r["pair"], r["months"]): r for r in evaluate.load("multi")
            if (full or r["pair"] in sample) and r["months"] == 12}
    if not rows or (full and set(k[0] for k in rows) <= sample):
        return
    keys = sorted(rows)
    n_pos = sum(rows[k]["positive"] for k in keys)
    title = "7. Full run at 12 months" if full else "6. Multi-agent pilot"
    print(f"\n== {title}: {len(keys)} tasks done ({n_pos} true warnings, {len(keys) - n_pos} negative "
          f"controls), cut-off(s) {sorted({k[1] for k in keys})}")

    # 6a. every method on the same tasks
    arms = {m: rows_by(m) for m in ("stats", "no_tools", "single", "single_blind", "multi_noverify", "multi",
                                    "multi_rule", "multi_guard")}
    arms = {m: r for m, r in arms.items() if all(k in r for k in keys)}
    table = {}
    for m, r in arms.items():
        pos = [r[k] for k in keys if r[k]["positive"]]
        neg = [r[k] for k in keys if not r[k]["positive"]]
        tp, fp = sum(x["flagged"] for x in pos), sum(x["flagged"] for x in neg)
        auc, lo, hi = auc_ci([x["score"] for x in pos], [x["score"] for x in neg]) if pos and neg else (float("nan"),) * 3
        table[m] = dict(sens=tp / max(len(pos), 1), tp=tp, n_pos=len(pos), far=fp / max(len(neg), 1), fp=fp,
                        n_neg=len(neg), auc=auc, ci=(lo, hi))
        print(f"{m:15} sens {tp}/{len(pos)} = {table[m]['sens']:.2f}  false+ {fp}/{len(neg)} = {table[m]['far']:.2f}  "
              f"AUC {auc:.3f} {fmt_ci((lo, hi), 3)}")
    comps = []
    for a_, b_ in (("multi", "multi_noverify"), ("multi", "single"), ("multi", "stats"), ("multi", "no_tools"),
                   ("single", "stats"), ("multi_rule", "multi"), ("multi_guard", "multi")):
        if a_ in arms and b_ in arms and n_pos and len(keys) - n_pos:
            pa, na = split(arms[a_], keys)
            pb, nb = split(arms[b_], keys)
            if pa == pb and na == nb:  # identical scores (the verdict rule never changes them)
                d, lo, hi, p = 0.0, 0.0, 0.0, 1.0
            else:
                d, lo, hi, p = delong_paired(pa, na, pb, nb)
            posk = [k for k in keys if rows[k]["positive"]]
            negk = [k for k in keys if not rows[k]["positive"]]
            sa, sb, ps = mcnemar_exact([arms[a_][k]["flagged"] for k in posk], [arms[b_][k]["flagged"] for k in posk])
            fa, fb, pf = mcnemar_exact([arms[a_][k]["flagged"] for k in negk], [arms[b_][k]["flagged"] for k in negk])
            boot = (0.0, 0.0) if d == 0 and lo == hi else drug_bootstrap_diff(arms[a_], arms[b_], keys)
            comps.append(dict(a=a_, b=b_, d=d, ci=(lo, hi), p=p, only_a=sa, only_b=sb, p_sens=ps,
                              fa_a=fa, fa_b=fb, p_far=pf, boot=boot))
    # Holm over the main comparisons only; the guardrail arms (verdict rule, number check) are a separate question
    # and keep their own unadjusted p, so adding them never changes the main results.
    main = [c for c in comps if c["a"] not in ("multi_rule", "multi_guard")]
    for c, ph in zip(main, holm([c["p"] for c in main])):
        c["p_holm"] = ph
    for c in comps:
        c.setdefault("p_holm", c["p"])
    for c in comps:
        ph = c["p_holm"]
        print(f"{c['a']} vs {c['b']}: dAUC {c['d']:+.3f} {fmt_ci(c['ci'], 3)} drug bootstrap {fmt_ci(c['boot'], 3)} "
              f"p={c['p']:.3f} holm={ph:.3f}; true warnings only A {c['only_a']}, only B {c['only_b']} "
              f"(McNemar p={c['p_sens']:.3f}); false alarms only A {c['fa_a']}, only B {c['fa_b']} (p={c['p_far']:.3f})")

    # 6b. verifier and reassessment
    drafted = removed = by_id = by_num = by_llm = with_removal = verdict_changed = 0
    score_shift = []
    for k in keys:
        r = rows[k]
        rem = r.get("removed_claims") or []
        kept = r["report"].get("claims") or []
        drafted += len(rem) + len(kept)
        removed += len(rem)
        for c in rem:
            why = c.get("why", "")
            if why.startswith("cites no valid"):
                by_id += 1
            elif why.startswith("numbers not found"):
                by_num += 1
            else:
                by_llm += 1
        if rem:
            with_removal += 1
            rep = r["report"]
            verdict_changed += rep.get("verdict_before_critic") != rep["verdict"]
            score_shift.append(rep["score"] - rep.get("score_before_critic", rep["score"]))
    print(f"Verifier: {drafted} drafted claims, {removed} removed ({removed / max(drafted, 1):.1%}): "
          f"ID check {by_id}, number check {by_num}, meaning check (LLM) {by_llm}. Tasks with a removal "
          f"{with_removal}/{len(keys)}; verdict changed on reassessment {verdict_changed}; mean score change "
          f"{(sum(score_shift) / len(score_shift)) if score_shift else 0:+.3f}")

    # 6b'. verdict rule: which verdicts it changed, on which pairs
    if "multi_rule" in arms:
        fixes = [(k, arms["multi_rule"][k]["report"]["verdict_rule"]) for k in keys
                 if arms["multi_rule"][k]["report"].get("verdict_rule")]
        negk = [k for k in keys if not rows[k]["positive"]]
        posk = [k for k in keys if rows[k]["positive"]]
        f_a, f_b, p_far = mcnemar_exact([arms["multi_rule"][k]["flagged"] for k in negk],
                                        [arms["multi"][k]["flagged"] for k in negk])
        s_a, s_b, p_sens = mcnemar_exact([arms["multi_rule"][k]["flagged"] for k in posk],
                                         [arms["multi"][k]["flagged"] for k in posk])
        print(f"Verdict rule: changed {len(fixes)}/{len(keys)} verdicts; true warnings gained {s_a}, lost {s_b} "
              f"(McNemar p={p_sens:.3f}); false alarms added {f_a}, removed {f_b} (p={p_far:.3f})")
        for k, f in fixes:
            print(f"  {k[0]} ({'pos' if rows[k]['positive'] else 'neg'}): {f['from']} -> {f['to']}; "
                  f"in label {f['event_in_label']}, ROR signal {f['ror_signal']}, articles {f['articles']}")

    # 6c. orchestrator and specialists, from the logged questions and answers
    asks = [(k, a) for k in keys for a in rows[k].get("asks", [])]
    per_task = [rows[k].get("asks", []) for k in keys]
    all_three = sum({a["agent"] for a in t} >= {"data", "label", "literature"} for t in per_task)
    forced = sum(any(a.get("forced") for a in t) for t in per_task)
    follow = sum(any(sum(b["agent"] == a["agent"] for b in t) > 1 for a in t) for t in per_task)
    no_findings = sum(not rows[k].get("findings") for k in keys)
    print(f"Orchestrator: {len(asks) / len(keys):.1f} questions per task; all three agents consulted in "
          f"{all_three}/{len(keys)}; Data agent forced in {forced}; follow-up question in {follow}; "
          f"no final findings (step limit) in {no_findings}")
    for ag in ("data", "label", "literature"):
        aa = [a for _, a in asks if a["agent"] == ag]
        if aa:
            called = sum(a["tool_calls"] > 0 for a in aa)
            cites = sum(bool(E_ID.search(a["answer"])) for a in aa)
            print(f"  {ag:10} {len(aa)} answers; used its tool in {called} ({called / len(aa):.0%}); "
                  f"cited an evidence ID in {cites} ({cites / len(aa):.0%})")
    # Data agent fidelity: does its answer state the report count a and the ROR the tool returned?
    ok_a = ok_ror = n_ror = n = 0
    for k in keys:
        ev = [e for e in evidence.all_for(rows[k]["run_id"]) if e["tool"] == "report_counts"]
        ans = " ".join(a["answer"] for a in rows[k].get("asks", []) if a["agent"] == "data")
        if not ev or not ans:
            continue
        res = ev[0]["result"]
        n += 1
        ok_a += _num_close(float(res["a"]), ans)
        if res.get("ror") is not None:
            n_ror += 1
            ok_ror += _num_close(float(res["ror"]), ans)
    if n:
        print(f"  Data agent fidelity: states the tool's report count in {ok_a}/{n}; states its ROR in "
              f"{ok_ror}/{n_ror}")
    # Assessor rule: verdict "known" exactly when the label at the cut-off lists the event
    agree = n_lab = known_wrong = missed_known = 0
    for k in keys:
        ev = [e for e in evidence.all_for(rows[k]["run_id"]) if e["tool"] == "label_at_cutoff"]
        if not ev:
            continue
        n_lab += 1
        in_label = bool(ev[0]["result"].get("event_in_label"))
        known = rows[k]["report"]["verdict"] == "known"
        agree += in_label == known
        known_wrong += known and not in_label
        missed_known += in_label and not known
    if n_lab:
        print(f"  Assessor label rule: consistent in {agree}/{n_lab}; 'known' without label support {known_wrong}; "
              f"label lists event but not 'known' {missed_known}")
    secs = [rows[k]["seconds"] for k in keys]
    calls = [rows[k]["tool_calls"] for k in keys]
    print(f"  Cost: {sum(secs) / len(secs) / 60:.1f} min and {sum(calls) / len(calls):.1f} tool calls per task")
    guard_rows = {(r["pair"], r["months"]): r for r in evaluate.load("multi_guard") if (r["pair"], r["months"]) in rows}
    g_asks = [a for r in guard_rows.values() for a in r.get("asks", []) if "number_check" in a]
    if g_asks:
        flagged = [a for a in g_asks if a["number_check"]["bad"]]
        fixed = [a for a in flagged if not a["number_check"].get("bad_after_fix")]
        by_agent = {ag: sum(a["agent"] == ag for a in flagged) for ag in ("data", "label", "literature")}
        print(f"Specialist number check (multi_guard, {len(guard_rows)} tasks): {len(flagged)}/{len(g_asks)} answers had "
              f"an unverified number ({by_agent}); fixed on rewrite {len(fixed)}/{len(flagged)}")


if __name__ == "__main__":
    main()

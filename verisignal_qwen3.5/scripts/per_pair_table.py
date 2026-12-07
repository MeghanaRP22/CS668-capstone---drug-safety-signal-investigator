"""One row per Harpaz pair (137 pairs, 12 months before the label change): the true answer and every system's
verdict, score and flag, from the saved A100 and Colab runs. Column guide: results_a100/per_pair_137_columns.txt.

    uv run python scripts/per_pair_table.py            # writes results_a100/per_pair_137.csv
"""
import csv, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
os.environ['VERISIGNAL_RESULTS_DIR'] = str(ROOT / 'results_a100')
os.environ['VERISIGNAL_EVIDENCE_DB'] = str(ROOT / 'results_a100' / 'evidence.sqlite')
from verisignal import evaluate, evidence
from verisignal.agents.rules import apply_verdict_rule

def key(r): return (r['drug'], r['event'])
def m12(rows): return {key(r): r for r in rows if int(r['months']) == 12}

stats = m12(evaluate.load('stats'))
single = m12(evaluate.load('single'))
multi = m12(evaluate.load('multi'))
rule = {}
for k, r in multi.items():
    rep, fix = apply_verdict_rule(r['report'], [e['result'] for e in evidence.all_for(r['run_id'])])
    rule[k] = rep
def colab(arm, m):
    out = {}
    for l in open(ROOT / f'results_colab/models/{arm}/{m}.jsonl'):
        r = json.loads(l)
        if not r.get('error') and int(r['months']) == 12: out[key(r)] = r
    return out
ft_s, ft_m, b_s, b_m = colab('ft', 'single'), colab('ft', 'multi'), colab('base', 'single'), colab('base', 'multi')
keys = sorted(multi, key=lambda k: (not multi[k]['positive'], k[0].lower(), k[1].lower()))
for d in (stats, single, ft_s, ft_m, b_s, b_m, rule):
    assert set(d) == set(keys), len(set(keys) ^ set(d))
assert len(keys) == 137

yn = lambda b: 1 if b else 0
def agent_cols(prefix, r, verdict=None, score=None):
    rep = r['report']
    v = verdict if verdict is not None else rep['verdict']
    s = score if score is not None else rep['score']
    return {f'{prefix}_verdict': v, f'{prefix}_score': round(float(s), 3), f'{prefix}_flag': yn(v == 'new signal')}

rows = []
for i, k in enumerate(keys, 1):
    m = multi[k]; st = stats[k]
    row = {'pair_id': i, 'drug': k[0], 'event': k[1], 'true_answer': 'real reaction' if m['positive'] else 'safe control',
           'positive': yn(m['positive']), 'cutoff_date': m['cutoff'],
           'stats_reports_drug_event': int(st['a']), 'stats_ror': st['ror'], 'stats_ror_lower95': st['ror_lo'],
           'stats_score': round(float(st['score']), 4), 'stats_flag': yn(st['flagged'])}
    row.update(agent_cols('single', single[k]))
    row.update(agent_cols('multi_noverifier', m, m['report']['verdict_before_critic'], m['report']['score_before_critic']))
    row.update(agent_cols('multi', m))
    row.update(agent_cols('multi_verdictrule', m, rule[k]['verdict'], rule[k]['score']))
    row.update(agent_cols('ft_single', ft_s[k])); row.update(agent_cols('ft_multi', ft_m[k]))
    row.update(agent_cols('rebuiltbase_single', b_s[k])); row.update(agent_cols('rebuiltbase_multi', b_m[k]))
    # sanity: our stored flag must equal verdict == "new signal"
    for name, rec in (('single', single[k]), ('multi', m), ('ft_single', ft_s[k]), ('ft_multi', ft_m[k]),
                      ('rebuiltbase_single', b_s[k]), ('rebuiltbase_multi', b_m[k])):
        assert row[f'{name}_flag'] == yn(rec['flagged']), (name, k)
    rows.append(row)

out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'results_a100' / 'per_pair_137.csv'
with out.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('wrote', out, len(rows), 'rows,', len(rows[0]), 'columns')

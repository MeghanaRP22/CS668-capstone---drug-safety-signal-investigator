# Evidence for every number on the poster

All results are on the Harpaz et al. (2014) test set, with data cut 12 months
before the FDA label change. Model: Qwen2.5-3B in Ollama (temperature 0),
`base` = `qwen2.5:3b`, `fine-tuned` = `dsi-qwen`.

Every run saves one state file per case under `reports/backtest/states/<run>/`
with all evidence, tool calls (with their date filter), drafts and Critic
verdicts, so any single number can be traced back to the raw outputs.

## Test set

| Poster | Value | Source |
|---|---|---|
| Test cases | 137 pairs: 62 real, 75 harmless | `reports/reference/`, `src/dsi/reference.py` |
| Scored cases | 133 of 137 | `reports/baselines_harpaz.csv`: 4 pairs at 12 months have a `note` (no FAERS reports before the cut-off: ponatinib ×2, ursodeoxycholate ×2). All comparisons use the same 133 pairs (`same_pairs_as_baselines` in each summary). |

## Results (Fig. 7, Fig. 8)

| System | Caught (of 60) | False alarms (of 73) | Correct (of 133) | Source |
|---|---|---|---|---|
| Statistics only, PRR (Evans) | 24 | 5 | 92 | `reports/baselines_harpaz_summary.json` → `by_window.12m.b1_evans` |
| Single AI agent | 32 | 29 | 76 | `reports/backtest/single_agent_qwen2.5-3b_12m_summary.json` |
| Agent team, base model | 24 | 14 | 83 | `reports/backtest/agents_qwen2.5-3b_12m_summary.json` → `same_pairs_as_baselines` |
| Agent team, fine-tuned | 20 | 10 | 83 | `reports/backtest/agents_dsi-qwen_12m_summary.json` → `same_pairs_as_baselines` |
| Model from memory (no data) | flagged 128 of 133 | | | `reports/backtest/qwen_alone_qwen2.5-3b_12m_summary.json` (tp 59 + fp 69) |

Single vs multi-agent statistics (Wilson 95% CIs, McNemar exact p = 0.31):
`reports/backtest/compare_single_vs_multi_qwen2.5-3b_12m.json`, chart
`reports/figures/single_vs_multi.png`. Regenerate with
`python scripts/compare_systems.py` and `python scripts/plot_single_vs_multi.py`.

## Sourced reports

A report passes when the Critic's code checks pass (every sentence cited,
numbers match the evidence, no causal words, correct category). Source: the
last entry of `verdicts` in each state file.

| System | Pass | Source |
|---|---|---|
| Single AI agent | 27/133 (20%) | `single_agent_qwen2.5-3b_12m.csv` → `report_ok`; problems: 97 uncited, 13 wrong number, 9 causal |
| Agent team, base | 133/133 (100%) | `states/agents_qwen2.5-3b_12m/` |
| Agent team, fine-tuned | 131/133 (98%) | `states/agents_dsi-qwen_12m/` (2 fallback reports fail, see README "Known limitations") |

## Fine-tuning (Fig. 4–6)

| Poster | Value | Source |
|---|---|---|
| Practice cases | 54 pairs × 2 dates, no test drugs | `finetune/practice_pairs.csv`, `scripts/make_practice_pairs.py` |
| Training examples | 319 (287 train / 32 held out) | `finetune/train.jsonl` |
| GPU and time | Tesla T4 (free Colab), about 22 min | outputs of `finetune/dsi_qwen_finetune.ipynb` |
| Held-out loss | 0.597 → 0.070 → 0.050 → 0.040 | outputs of `finetune/dsi_qwen_finetune.ipynb` |
| Label agent right on its own | 44% → 99% | `model_rates.label_model_ok` in the two agents summaries |
| Literature: paper relevance | 36% → 45% | `model_rates.literature_model_labels` |
| Literature: summary | 9% → 28% | `model_rates.literature_model_text` |

## Other poster facts

| Poster | Source |
|---|---|
| Ciprofloxacin example (42 reports, ROR 1.83, verdict new signal, cut-off 31 Dec 2017) | `reports/runs/ciprofloxacin_AORTIC_ANEURYSM_20171231.json` |
| Repeatable: 125 of 125 re-runs identical | `reports/backtest/agents_dsi-qwen_12m_with_duplicates.csv` (125 pairs run twice, same category and flag) |
| 172 unit tests | `pytest -q` |

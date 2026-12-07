# VeriSignal prototype

**Question:** using only the evidence that existed before a past date, how early could a drug safety warning have
been found, and do small language-model agents find it earlier or more reliably than statistics alone?

Every method sees only data dated on or before a cut-off date *T* and is scored on the Harpaz et al. (2014)
reference set: 62 true warnings from 2013 FDA label changes and 75 negative controls, covering 44 drugs and 38
events. The agents run on a local small language model (Qwen3.5-4B through Ollama) with **no fine-tuning**.

*Status as of 2026-12-06: all runs behind the poster are finished. The next section lists the file behind each
poster number and the command that recomputes it.*

---

## Final results: where each poster number comes from

The poster's main numbers come from the runs on an NVIDIA A100 at the National Research Platform (NRP), saved in
`results_a100/`, and from the fine-tuning runs on Google Colab, saved in `results_colab/`. The `results/` folder
holds earlier runs (the laptop runs of November 16–18 and an earlier 60-task multi-agent pilot); only the
name-blinding numbers come from there. Unless stated, every run uses the
137 Harpaz pairs (62 true warnings, 75 negative controls) at a cut-off 12 months before the label change.

| Poster item | Files | Recompute with |
|---|---|---|
| Fig. 2, Table 1 and the Results bullets (AUC 0.71, 0.70, 0.72, 0.75, 0.75) | `results_a100/stats.jsonl`, `single.jsonl`, `multi.jsonl`, `evidence.sqlite` | command A, section 7 |
| Table 2 (agent measures) and Table 3 (guardrails: 35 of 567 claims removed, 4 verdicts fixed) | `results_a100/multi.jsonl`, `evidence.sqlite` | command A, section 7 |
| Table 3, specialist number check (60 tasks) | `results_a100/multi_guard.jsonl` | command A, section 6 |
| Model alone (60-task pilot, AUC 0.55) | `results_a100/no_tools.jsonl` | command A, section 6 |
| Fig. 3, Qwen3.5-4B row (0.65 → 0.67) | `results_a100/per_pair_137.csv` (single and multi flags) | yes/no AUC = (caught / 62 + (1 − false alarms / 75)) / 2 |
| Fine-tuned vs untuned Qwen3.5-4B (multi-agent AUC 0.72 vs 0.71, p = 0.31) | `results_colab/models/ft/`, `results_colab/models/base/` | command B |
| Name blinding (411 tasks, laptop; the model named the hidden drug in 11 tasks) | `results/single.jsonl`, `single_blind.jsonl`, `single_blind_guess.jsonl` | `uv run --with scipy python scripts/draft2_analysis.py` |
| Qwen2.5-3B rows (Fig. 3, the second-model and QLoRA bullets) | Meghana's repository, not this one | — |

Command A, the A100 runs:

```bash
VERISIGNAL_RESULTS_DIR=results_a100 VERISIGNAL_EVIDENCE_DB=results_a100/evidence.sqlite \
  uv run --with scipy python scripts/draft2_analysis.py
```

Command B, fine-tuned (`ft`) vs untuned (`base`) model, both built through the same conversion steps:

```bash
uv run --with scipy python scripts/compare_models.py \
  ft_multi=results_colab/models/ft:multi base_multi=results_colab/models/base:multi \
  ft_single=results_colab/models/ft:single base_single=results_colab/models/base:single \
  --pair ft_multi:base_multi --pair ft_single:base_single
```

`results_a100/analysis_full12.txt` is the saved output of command A from the NRP run; re-running the command gives
the same numbers. The agents' saved reports are in the `.jsonl` files, one line per task; `evidence.sqlite` is the
evidence ledger, every tool result the agents saw, stored under the IDs (E1, E2, …) that their claims cite.

**One table per pair.** `results_a100/per_pair_137.csv` has one row for each of the 137 pairs: the true answer and
every system's verdict, score and flag (statistics, single agent, multi-agent with and without the verifier and the
verdict rule, and the fine-tuned and untuned models from Colab). `scripts/per_pair_table.py` builds it from the saved
runs, and `results_a100/per_pair_137_columns.txt` explains each column.

**Figures.** `figures/` contains `fig1_architecture.png`, `fig1_architecture.pdf`, `fig2.png`, and `fig3.png`.


**Notebooks** (`notebooks/`) show how each GPU run was started:

| Notebook | What it ran |
|---|---|
| `VeriSignal_A10.ipynb` | Main NRP notebook: set-up, then statistics, model alone, single and multi-agent runs (`scripts/a10_draft2.sh`). Used on the A100 for `results_a100/`. |
| `VeriSignal_A100_guard.ipynb`, `VeriSignal_A100_guard_v2.ipynb` | The specialist number check (`multi_guard`) on the A100; version 2 installs a code update built into its first cell. |
| `VeriSignal_A100_finetune.ipynb` | NRP: teacher runs with Qwen3.5-9B on training pairs without any test drug, and the training data for Colab. |
| `VeriSignal_Colab_train.ipynb` | Colab A100: LoRA training, building both models, and the test runs saved in `results_colab/`. |

Some notebooks carry a copy of the code as it was on the day they ran. The code in `src/` is the newest version, built on
those copies with later changes. The trained LoRA weights (85 MB per file) are not stored here; their settings and training logs are in
`results_colab/finetune/lora/`.

---

## Architecture

```
 ┌────────────────────────── Data sources (public) ──────────────────────────┐
 │  openFDA: FAERS adverse event reports (2004+)                             │
 │  DailyMed: every published version of each drug label                     │
 │  PubMed: article titles and dates                                         │
 └───────────────────────────────────┬───────────────────────────────────────┘
                                     │  HTTP cache (SQLite) + per-host rate limits
 ┌───────────────────────────────────▼───────────────────────────────────────┐
 │  Date-locked tools: MCP server, one process per (pair, cut-off) run        │
 │  T and run ID are fixed by environment at start-up; no tool takes a date.  │
 │   report_counts  report_trend  label_at_cutoff  search_literature          │
 │   read_evidence                                                            │
 │  Every result is saved in the evidence store with an ID (E1, E2, ...).     │
 └──────────────┬──────────────────────────────────────────┬─────────────────┘
                │                                          │
 ┌──────────────▼──────────────┐   ┌───────────────────────▼─────────────────────────────┐
 │ Stage 1: statistics         │   │ Stage 2: agents (LangGraph + Qwen3.5-4B)             │
 │ 2x2 counts → ROR, 95% CI,   │   │                                                     │
 │ PRR, chi-squared            │   │  Orchestrator ◄─► Data / Label / Literature agents  │
 │ flag: ROR CI lower bound >1 │   │  (asks, reads answer, decides next) ─► Orchestrator:│
 └──────────────┬──────────────┘   │  draft ─► Critic ─► Orchestrator: re-score          │
                │                  │                                                     │
                │                  │  Report: new signal / known / insufficient,         │
                │                  │  score 0–1, claims that each cite [E#]              │
                │                  └───────────────────────┬─────────────────────────────┘
 ┌──────────────▼──────────────────────────────────────────▼─────────────────┐
 │  Evaluation: same 137 pairs for every method, T = 24, 12, 6 months before  │
 │  each label change → sensitivity, false-alarm rate, AUC, lead time         │
 └───────────────────────────────────────────────────────────────────────────┘
```

### Components

| File | Role |
|---|---|
| [config.py](src/verisignal/config.py) | Settings: model, cut-offs, date mode; loads API keys from `.env` |
| [http_cache.py](src/verisignal/http_cache.py) | Caches every web request by URL; rate limits per host; API keys never stored |
| [reference.py](src/verisignal/reference.py) | Loads the Harpaz set, MedDRA terms per event, and every pair's cut-off dates |
| [openfda.py](src/verisignal/openfda.py) | Date-locked report counts: 2x2 table and yearly trend |
| [labels.py](src/verisignal/labels.py) | DailyMed label version in force at *T*; searches its text for the event |
| [pubmed.py](src/verisignal/pubmed.py) | PubMed search limited to articles published on or before *T* |
| [stats.py](src/verisignal/stats.py) | ROR with 95% CI, PRR, chi-squared; ROR and Evans flag rules |
| [evidence.py](src/verisignal/evidence.py) | Evidence store (SQLite): E1, E2, ... per run |
| [mcp_server.py](src/verisignal/mcp_server.py) | MCP server exposing the date-locked tools |
| [agents/common.py](src/verisignal/agents/common.py) | Model factory, MCP session helper, shared rules and verdict guide |
| [agents/schema.py](src/verisignal/agents/schema.py) | Structured outputs: Report, Claim, ClaimCheck |
| [agents/single.py](src/verisignal/agents/single.py) | Model-alone check and single agent |
| [agents/multi.py](src/verisignal/agents/multi.py) | Multi-agent graph: one orchestrator, three specialist agents, critic |
| [evaluate.py](src/verisignal/evaluate.py) | Runs methods over pairs × cut-offs (resumable); computes metrics |
| [blinding.py](src/verisignal/blinding.py) | Name-blinding: replaces every name of the drug with a code such as D417 |
| [guess.py](src/verisignal/guess.py) | Leak check for blinded runs: can the model still name the drug? |
| [cli.py](src/verisignal/cli.py) | `verisignal run / metrics / compare / guess / evidence` |
| [tests/test_date_gate.py](tests/test_date_gate.py) | Date gate, cut-off, negative-control, statistics and critic tests |
| [tests/test_blinding.py](tests/test_blinding.py) | Name-blinding and zero-report tests |

### Methods compared

| Method | What it is | Why it is there |
|---|---|---|
| `stats` | ROR from openFDA counts; flag when the 95% CI lower bound is above 1 | The classical baseline |
| `no_tools` | The model alone, no data | Memorization check: agent gains that do not beat it cannot be credited to the evidence |
| `single` | One agent holding every date-locked tool | The simpler agent baseline the professor asked for |
| `multi` | One Orchestrator agent that directs the Data, Label and Literature agents, plus an independent Critic | The full system |
| `single_blind`, `multi_blind` | The same agents with the drug's name replaced by a code everywhere | Memorization check: the model cannot recall a later warning about a drug it cannot identify |
| `multi_guard` | `multi` plus the specialist number check: every number in a specialist's answer must be in its own tool results (or a simple total of them), else one rewrite, else flagged | Guardrail arm: does checking specialists before the Orchestrator uses them help? |
| `multi_rule` | `multi` plus the verdict rule ([agents/rules.py](src/verisignal/agents/rules.py)): "known" only if the label lists the event; "new signal" only if it does not and there is a signal or an article | Guardrail arm: enforces the decision guide in code. It runs last and reads only the run's tool results, so the analysis also applies it to stored `multi` runs |

All LLM methods use the same model at temperature 0, fixed seed, thinking mode off.

Built and tested but not run for the poster: `multi_blind`, and `multi_revise` (critique-and-revise: the orchestrator
repairs claims the verifier removed and the verifier re-checks them; see `agents/multi.py`). No results from them
are reported.

### How the hard parts are handled

- **No data after *T*.** The cut-off is set when the tool server starts; no tool accepts a date. Every openFDA
  query carries a date clause, DailyMed returns the newest label version published on or before *T*, and PubMed
  searches stop at *T*. Live tests confirm no record after *T* comes back.
- **Report versions.** openFDA keeps only the latest version of each report. In the default `strict` mode a report
  counts only if both its first-received and latest-update dates are on or before *T*. This prevents leakage but
  drops cases updated later (about 4% for pantoprazole). `VERISIGNAL_DATE_MODE=lenient` keeps them.
- **Drug names.** Matched by ingredient across openFDA's harmonized names (`generic_name`, `substance_name`) and
  the names written on the report (`activesubstancename`, `medicinalproduct`).
- **Event definitions.** Each event concept uses the narrow MedDRA preferred terms published with the Harpaz set.
- **Cut-off dates.** "*k* months before" a label change in month *M* means data up to the last day of the month
  before *M − k*.
- **Negative controls.** Each takes the earliest label-change month among the true warnings for the same drug.
  Every negative-control drug has at least one true warning, so no fallback is needed.
- **Lead time.** For each true warning, the earliest cut-off (24, 12 or 6 months) at which it is flagged. Each
  pair counts once, so repeated alerts add nothing.
- **Orchestrator.** One agent runs the review. Its only tools are the three specialists (`ask_data_agent`,
  `ask_label_agent`, `ask_literature_agent`), so it never touches data itself. It starts with the Data agent,
  decides from each answer whom to ask next, may ask each agent one follow-up (two questions at most), and stops
  when it has enough. If it never asks the Data agent, the Data agent is called anyway and the call is logged as
  forced. Every question, answer and tool count is saved in the result (`asks`). A specialist failure fails the
  task so the next run retries it.
- **Critic.** First a deterministic check: every number in a claim must appear in the cited evidence (allowing
  for rounding; "95%" and thresholds such as "above 1" are exempt). Then the model judges meaning only, with a
  glossary of the evidence fields. Removed claims are logged with the reason, and the Orchestrator re-scores.
- **Zero reports.** When no report names both the drug and the event, `report_counts` returns the counts and a note
  but no ROR: the ROR then comes only from the 0.5 added to every cell and can be huge (2,157 for ponatinib and
  DRESS). Before this fix (2026-11-17) the single agent flagged 8 such pairs. The statistics baseline never flags
  them and scores them 0 for the AUC.
- **Name-blinding.** In `*_blind` runs the tool server still queries every source with the real name, but replaces
  every name of the drug with a random code (for example D417) in everything it returns and stores, and accepts only
  the code as an argument. Names covered: the reference name and any word containing its stem (salt forms,
  "ursodeoxycholic", "dexmethylphenidate"), listed synonyms ("ursodiol", "mesalazine"), and brand names from FDA labels
  and DailyMed titles ("Protonix", "Truvada"). Plain product words ("Anti Dandruff") and other ingredients of
  combination products ("efavirenz" for emtricitabine) are never hidden. The event name is kept. Details can still
  give the drug away, so `verisignal guess` asks the model to name the drug from the blinded evidence and reports
  results separately for tasks where it could not.
- **Verdict rule.** "New signal" needs positive evidence: a statistical signal or literature linking the drug and
  event. An event missing from the label is not evidence on its own.

---

## Early results (laptop runs, November 2026)

These are the first runs, kept for the record; the poster uses the final results listed at the top.

### Statistics baseline (complete: 137 pairs × 3 cut-offs, strict date mode)

| Months before label change | True warnings caught | Negative controls flagged | AUC |
|---|---|---|---|
| 24 | 42% (26 of 62) | 17% | 0.71 |
| 12 | 52% | 20% | 0.71 |
| 6 | 55% | 19% | 0.76 |

- 35 of 62 true warnings (56%) were caught at some cut-off; 26 of them already at 24 months.
- Mean lead time 11.5 months over all true warnings (20.4 months over the ones caught).
- Evans rule (≥3 reports, PRR ≥ 2, chi-squared ≥ 4): 37–44% caught, 8–12% false alarms.
- 11 true warnings had no matching reports at 24 months (5 at 6 months); no counting method can flag those.

These match the team's earlier openFDA numbers (57% / 18% at 6 months, 44% at 24 months) within about 2 points.

### Single agent (complete: 137 pairs × 3 cut-offs, zero-report tasks re-run with the fixed tool)

| Months before label change | True warnings caught | Negative controls flagged | AUC |
|---|---|---|---|
| 24 | 40% (25 of 62) | 19% | 0.70 |
| 12 | 50% | 19% | 0.74 |
| 6 | 56% | 17% | 0.77 |

- Mean lead time 11.5 months; 58% of true warnings caught at some cut-off (statistics: 11.5 months, 56%).
- Agrees with statistics on 397 of 411 tasks (`verisignal compare single`). Extra catches come from articles
  published before the cut-off: alfuzosin and thrombocytopenia (all three cut-offs) and clopidogrel and hemophilia
  A (12 and 6 months). It misses 4 true warnings statistics catch by calling them "known": only for
  methylphenidate did the label really mention the event (Raynaud's); for guanfacine and levetiracetam the label tool
  found no mention, and for rosuvastatin no label at all. One extra false alarm (sorafenib, from articles); the two
  it avoided (clopidogrel and hypercalcemia) are the same error, "known" without label support.
- **Unsupported "known" verdicts:** 44 of its 55 "known" verdicts contradict the label tool, which reported the event
  absent. The model misreads "label found" as "event on the label". A deterministic check (as the critic does for
  numbers) would catch this; it was added later as the verdict rule (`multi_rule`).
- None of the 87 zero-report tasks is flagged now (82 insufficient, 5 known). Before the fix the tool returned a
  continuity-corrected ROR for them and the agent flagged 8.

### Agent smoke tests (pantoprazole)

| Pair | ROR (95% CI) at 24 months | `single` | `multi` | `no_tools` |
|---|---|---|---|---|
| Taste disorders (true warning) | 1.01 (0.90–1.15) | insufficient | insufficient | new signal, 0.65 |
| Hematopoietic disorders (true warning) | 2.64 (lower bound > 1) | new signal, 0.95 | new signal, 0.92 | — |

The model alone flagged taste disorders with no data, which is the memorization the `no_tools` check measures.

Speed on an M4 with 16 GB: `no_tools` ~20 s per task, `single` ~1–1.5 min, `multi` ~2 min.

---

## Setup

```bash
ollama pull qwen3.5:4b          # or qwen3.5:9b, then set VERISIGNAL_MODEL=qwen3.5:9b
uv sync
uv run pytest                   # offline tests
uv run pytest -m live           # also checks openFDA and DailyMed never return data after T
```

API keys go in a `.env` file in this folder (git-ignored, read automatically; environment variables with the
same names take precedence). Keys are sent with each request but never written to the request cache.

```
OPENFDA_API_KEY=...      # https://open.fda.gov/apis/authentication/  (1,000 → 120,000 requests/day)
NCBI_API_KEY=...         # NCBI account settings (3 → 10 requests/second)
```

## Running

```bash
uv run verisignal run stats                       # 411 tasks, a few minutes
uv run verisignal run single                      # ~8–10 hours
caffeinate -i uv run verisignal run multi         # ~14 hours; caffeinate keeps the Mac awake
uv run verisignal run no_tools --months 24        # one cut-off only
uv run verisignal run single --drug pantoprazole  # one drug only
uv run verisignal metrics                         # sensitivity, false alarms, AUC, lead time
uv run verisignal compare single                  # added value over statistics: extra catches, extra false alarms, earlier flags
uv run verisignal run single_blind                # the same agent with the drug's name replaced by a code
uv run verisignal compare single_blind --baseline single   # what the agent loses without the name
uv run verisignal guess single_blind              # leak check: can the model still name the drug?
uv run verisignal evidence "<run_id>"             # stored evidence for one run
```

For long runs, `nohup scripts/run_until_done.sh multi &` keeps restarting the run until every task has a result: it
retries failed tasks, restarts if no result arrives for 20 minutes, and keeps the Mac awake (lid open). Model replies
are capped at 2,048 tokens with a 5-minute timeout, so a runaway reply fails one task instead of stalling the run.

Runs append to `results/<method>.jsonl` and resume where they stopped; failed tasks are retried on the next run.
All web requests are cached in `data/cache/`, so re-runs do not re-query any API.

## Known limitations

- openFDA's latest-version-only data forces a choice between dropping updated cases (strict) and leakage
  (lenient). FDA's quarterly files, which keep every version, would remove this trade-off.
- No duplicate-report removal or full drug-name standardization yet.
- Suspect and concomitant drugs are not separated (openFDA cannot tie a drug's role to the same drug entry in a query).
- DailyMed label history starts around 2006; when no version was published before *T*, the label agent says so.
- The model was trained long after 2013 and may know these warnings. `no_tools` measures that memory and the
  `*_blind` methods block recall by name; neither can rule out recognition from details, which `guess` measures.
- A 4B model is weaker at multi-step tool use and at judging claims. The larger Qwen3.5-9B was used only as the
  teacher that produced the fine-tuning examples.

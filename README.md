# Drug Safety Signal Investigator (DSI)

CS668 Analytics Capstone Project, Pace University
Team: Meghana Rampura Puttaswamy, Vishnu Sai Reddy Alla
Advisor: Dr. Krishna Bathula

A team of small AI agents that checks a possible drug side effect the way a
safety reviewer would: is it already on the drug label, is it reported more
often than expected in FDA FAERS, and is there published research on it? The
system writes a short report in which every sentence cites its evidence.

Everything runs locally: one small open model (Qwen2.5-3B) in Ollama on a
laptop. Fine-tuning was done once on a free Google Colab T4 GPU.

**Where each number on the poster comes from:** see
[`docs/EVIDENCE.md`](docs/EVIDENCE.md).

## Team builds

This repository holds both team builds of the same workflow (time-locked
evidence, Label / Data / Literature agents, cited report, Critic). Both use the
same 137 Harpaz drug-event pairs, and the poster reports both models.

| Build | Model | Where | How to run |
|---|---|---|---|
| DSI (Meghana) | Qwen2.5-3B, base and QLoRA fine-tuned | `main` branch (this page) | Setup below, then `streamlit run app/streamlit_app.py` |
| VeriSignal (Vishnu) | Qwen3.5-4B, base and LoRA fine-tuned | [`dev` branch](https://github.com/MeghanaRP22/CS668-capstone---drug-safety-signal-investigator/tree/dev) | See the README on that branch (`uv sync`, `uv run verisignal ...`) |

The two builds are separate Python projects with their own setup, so they are
kept on separate branches.

## How it works

1. **Time lock.** Each test case has a date T (12 months before the FDA
   changed the label). The three data servers (FAERS, DailyMed labels, PubMed)
   only return data dated on or before T, so the system cannot see the future.
2. **Three specialist agents** answer one question each: Label agent (on the
   label at T?), Data agent (PRR/ROR, computed by code), Literature agent
   (relevant papers?).
3. **Supervisor** writes a 2–5 sentence report; every sentence cites [E1]…[En].
4. **Critic** checks the report with code: missing citations, numbers that do
   not match the evidence, causal words, wrong category. Up to 3 drafts; after
   that a code-written fallback report is used.
5. **LangGraph orchestrator** runs the same fixed order every time. Code makes
   the final verdict; the model only writes text. Temperature 0 and caching make
   runs repeatable.

Single-agent baseline: the same model and evidence, but one call decides and
writes everything, with no Critic (`src/dsi/single_agent.py`).

## Code map

| Part | Files |
|---|---|
| Data connectors (FAERS, labels, PubMed) | `src/dsi/connectors/faers.py`, `labels.py`, `literature.py` |
| Time-locked MCP servers | `src/dsi/mcp_servers.py`, `src/dsi/agents/mcp_client.py` |
| Drug / event name normalisation | `src/dsi/normalize.py`, `src/dsi/mappings.py` |
| Statistics (PRR, ROR, chi-square, CIs) | `src/dsi/stats/disproportionality.py`, `src/dsi/baselines.py` |
| Shared state and evidence | `src/dsi/state.py` |
| ToolBox (permissions, 8 calls per agent, log, cache) | `src/dsi/agents/tools.py` |
| Agents | `src/dsi/agents/label_agent.py`, `data_agent.py`, `literature_agent.py`, `supervisor_agent.py`, `critic_agent.py` |
| Orchestrator (LangGraph) | `src/dsi/graph.py` |
| Model access (Ollama) | `src/dsi/llm.py` |
| Single-agent baseline | `src/dsi/single_agent.py` |
| Test set (Harpaz 2014) | `src/dsi/reference.py`, `reports/reference/` |
| Backtest and comparison | `src/dsi/backtest.py`, `scripts/backtest_agents.py`, `scripts/baselines_harpaz.py`, `scripts/compare_systems.py`, `scripts/plot_single_vs_multi.py` |
| Fine-tuning data | `src/dsi/finetune_data.py`, `scripts/make_practice_pairs.py`, `scripts/rebuild_train.py`, `finetune/practice_pairs.csv`, `finetune/train.jsonl` |
| Fine-tuning (Colab notebook, with outputs) | `finetune/dsi_qwen_finetune.ipynb`, `finetune/Modelfile` |
| Unit tests (172) | `tests/` |

## Hardware

| Step | Where it ran |
|---|---|
| All agent runs, baselines and evaluation | Personal laptop (MacBook), Ollama, `qwen2.5:3b` Q4, CPU/Apple GPU |
| Fine-tuning (QLoRA) | Free Google Colab, NVIDIA Tesla T4 16 GB, about 22 minutes (GPU name and timing are printed in the notebook outputs) |

No paid GPU, A100 or National Research Platform resources were used for the
results in this repository.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env          # add OPENFDA_API_KEY and NCBI_API_KEY
ollama pull qwen2.5:3b
pytest -q                     # 172 tests
```

## Reproduce the results

```bash
# Statistics baselines (PRR / ROR) on the Harpaz test set
python scripts/baselines_harpaz.py

# Multi-agent system, base model
DSI_MODEL=qwen2.5:3b python scripts/backtest_agents.py --system agents --months 12

# Multi-agent system, fine-tuned model (build it first, see below)
DSI_MODEL=dsi-qwen python scripts/backtest_agents.py --system agents --months 12

# Single-agent baseline and "model from memory" baseline
python scripts/backtest_agents.py --system single_agent --months 12
python scripts/backtest_agents.py --system qwen_alone --months 12

# Single vs multi-agent comparison (Wilson CIs, McNemar) and chart
python scripts/compare_systems.py --model qwen2.5:3b --months 12
python scripts/plot_single_vs_multi.py
```

Each run writes a per-case CSV, a summary JSON and one saved state per case
(all evidence, tool calls, drafts and Critic verdicts) under
`reports/backtest/`.

## Fine-tuning

1. `scripts/make_practice_pairs.py` builds 54 practice drug–event pairs that
   share no drug with the test set, at two dates (2010, 2016).
2. The agents run on them; only answers that pass the code checks (or are
   corrected by code) are kept: 319 examples in `finetune/train.jsonl`
   (287 train / 32 held out).
3. `finetune/dsi_qwen_finetune.ipynb` (Colab, T4): QLoRA, 4-bit NF4, r = 16,
   alpha = 32, 3 epochs, assistant-only loss. Held-out loss 0.597 → 0.040.
4. The adapter is merged, converted to GGUF Q4_K_M and loaded in Ollama with
   `ollama create dsi-qwen -f finetune/Modelfile`.

The GGUF and adapter files are large and are not stored in Git; they can be
rebuilt with the notebook.

Note on the notebook outputs: cells 9 to 11 show Google Drive "mount failed"
errors from a dropped Colab session. Cell 12 remounts Drive and cell 14 repeats
the base vs fine-tuned test; no results were changed.

## Known limitations

- One time window (12 months before the label change); 133 scored pairs, so
  confidence intervals are wide.
- With the fine-tuned model, 2 of 133 code-written fallback reports have a
  sentence without a citation (lacosamide–osteonecrosis of the jaw,
  rilpivirine–nephrotic syndrome). This is why the poster reports 98% for that
  system. The cause is the fallback template for zero-report cases.
- FAERS counts are not incidence rates and do not show that a drug causes an
  event.

## Workflow

One branch per Jira story (`feature/DSI-<number>-<short-name>`), merged into
`develop` through pull requests, then `develop` into `main` for release.

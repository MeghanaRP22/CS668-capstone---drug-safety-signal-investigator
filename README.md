# Drug Safety Signal Investigator: CS668 Capstone, Team 13

CS668 Analytics Capstone Project, Pace University
Team: Meghana Rampura Puttaswamy, Vishnu Sai Reddy Alla
Advisor: Dr. Krishna Bathula

**Question:** using only the evidence that existed before a past date, can a team of small
AI agents find a drug safety warning before the FDA added it to the drug label?

## One workflow, two builds

Both builds follow the same workflow:

1. **Time lock.** Every check sees only data dated on or before a cut-off date.
2. **Three evidence agents.** Label agent (is the side effect on the label at that date?),
   Data agent (FDA FAERS report statistics: PRR, ROR, chi-square), Literature agent (PubMed papers).
3. **Cited report.** One agent writes the answer, and every claim cites an evidence ID (E1, E2, ...).
4. **Critic.** A checker verifies the report and sends it back if a claim is not supported.
5. **Answer:** known / new signal / insufficient evidence.

Both builds are tested on the same 137 drug-side effect pairs from Harpaz et al. (2014):
62 true warnings (2013 FDA label changes) and 75 negative controls.

| Folder | Build | Model | Highlights | How to run |
|---|---|---|---|---|
| [`meghana_dsi_qwen2.5/`](meghana_dsi_qwen2.5/) | DSI | Qwen2.5-3B, base and QLoRA fine-tuned | Fixed LangGraph workflow with MCP tools, Supervisor and Critic; Streamlit demo app | [README](meghana_dsi_qwen2.5/README.md) |
| [`vishnu_verisignal_qwen3.5/`](vishnu_verisignal_qwen3.5/) | VeriSignal | Qwen3.5-4B, base and LoRA fine-tuned | Orchestrator agent, 0 to 1 score (AUC), 3 cut-offs, A100 runs | [README](vishnu_verisignal_qwen3.5/README.md) |

The two folders are separate Python projects with their own setup. Open a terminal in the
folder you want to run.

## Quick start

```bash
# DSI (Qwen2.5-3B)
cd meghana_dsi_qwen2.5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
ollama pull qwen2.5:3b
pytest -q                               # 172 tests
streamlit run app/streamlit_app.py      # demo app

# VeriSignal (Qwen3.5-4B)
cd vishnu_verisignal_qwen3.5
ollama pull qwen3.5:4b
uv sync
uv run pytest                           # offline tests
uv run verisignal run multi --drug pantoprazole --months 24 --limit 1
```

API keys (`OPENFDA_API_KEY`, `NCBI_API_KEY`) are optional for a quick test; put them in a `.env`
file inside the project folder. Never commit `.env`.

## Where the poster numbers come from

- DSI: [`meghana_dsi_qwen2.5/docs/EVIDENCE.md`](meghana_dsi_qwen2.5/docs/EVIDENCE.md)
- VeriSignal: the first section of [`vishnu_verisignal_qwen3.5/README.md`](vishnu_verisignal_qwen3.5/README.md)

## History

Each build keeps its full commit history. The DSI work was developed on the `develop`
branch and VeriSignal on the `dev` branch; both branches are kept unchanged as a record.

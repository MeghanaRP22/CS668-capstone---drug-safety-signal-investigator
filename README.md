# Drug Safety Signal Investigator: CS668 Capstone, Team 13

CS668 Analytics Capstone Project, Pace University
Team: Meghana Rampura Puttaswamy, Vishnu Sai Reddy Alla
Advisor: Dr. Krishna Bathula

**Question:** using only the evidence that existed before a past date, can a team of small
AI agents find a drug safety warning before the FDA added it to the drug label?

## Workflow

Our project follows this workflow:

1. **Time lock.** Every check sees only data dated on or before a cut-off date.
2. **Three evidence agents.** Label agent (is the side effect on the label at that date?),
   Data agent (FDA FAERS report statistics: PRR, ROR, chi-square), Literature agent (PubMed papers).
3. **Cited report.** One agent writes the answer, and every claim cites an evidence ID (E1, E2, ...).
4. **Critic.** A checker verifies the report and sends it back if a claim is not supported.
5. **Answer:** known / new signal / insufficient evidence.

We tested our system on 137 drug-side effect pairs from Harpaz et al. (2014):
62 true warnings (2013 FDA label changes) and 75 negative controls.

| Folder | Model | Highlights | Details |
|---|---|---|---|
| [`dsi_qwen2.5/`](dsi_qwen2.5/) | Qwen2.5-3B, base and QLoRA fine-tuned | LangGraph workflow with MCP tools, Supervisor and Critic; Streamlit demo app | [README](dsi_qwen2.5/README.md) |
| [`verisignal_qwen3.5/`](verisignal_qwen3.5/) | Qwen3.5-4B, base and LoRA fine-tuned | Orchestrator agent, 0 to 1 score (AUC), 3 cut-offs, A100 runs | [README](verisignal_qwen3.5/README.md) |

Each folder is a separate Python project with its own README.

## Quick start

Qwen2.5-3B (dsi_qwen2.5):

    cd dsi_qwen2.5
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt && pip install -e .
    ollama pull qwen2.5:3b
    pytest -q                               # 172 tests
    streamlit run app/streamlit_app.py      # demo app

Qwen3.5-4B (verisignal_qwen3.5):

    cd ../verisignal_qwen3.5
    ollama pull qwen3.5:4b
    uv sync
    uv run pytest                           # offline tests
    uv run verisignal run multi --drug pantoprazole --months 24 --limit 1

API keys (OPENFDA_API_KEY, NCBI_API_KEY) are optional for a quick test; put them in a .env
file inside the project folder. Never commit .env.

## Where the poster numbers come from

- Qwen2.5-3B: [dsi_qwen2.5/docs/EVIDENCE.md](dsi_qwen2.5/docs/EVIDENCE.md)
- Qwen3.5-4B: the first section of [verisignal_qwen3.5/README.md](verisignal_qwen3.5/README.md)


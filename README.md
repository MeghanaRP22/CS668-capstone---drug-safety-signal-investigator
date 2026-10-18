# Drug Safety Signal Investigator

CS668 Analytics Capstone Project
Team: Meghana Rampura Puttaswamy, Vishnu Sai Reddy Alla
Instructor: Dr. Krishna Bathula

A multi-agent system that finds disproportionately reported adverse events in
FDA FAERS data, checks them against drug labels and published literature, and
writes a signal assessment report where every claim cites its source.

## Project structure
- `src/dsi/connectors/` — data access (openFDA FAERS, drug labels, PubMed, ClinicalTrials.gov)
- `src/dsi/stats/` — disproportionality statistics (PRR, ROR, confidence intervals)
- `src/dsi/agents/` — planner, data, label, literature and critic agents
- `tests/` — unit tests
- `notebooks/` — experiments and demos
- `data/` — downloaded data (not committed)

## Setup
1. `python -m venv .venv` and activate it
2. `pip install -r requirements.txt`
3. `pip install -e .` to install the `src/dsi` package for local development
4. Copy `.env.example` to `.env` and add your API keys

## Workflow
One branch per Jira story: `feature/DSI-<number>-<short-name>`, merged to `main`
through a reviewed pull request.

## DSI-2: Querying FAERS
The openFDA connector returns the number of reports matching a drug and
MedDRA adverse-event term. An optional received-date cutoff is inclusive.
Successful counts are cached under `cache/openfda/`; cache files are ignored by
Git.

```powershell
python -m dsi.connectors.faers ciprofloxacin "aortic aneurysm" --received-before 2017-12-31
```

Set `OPENFDA_API_KEY` in `.env` or the environment to use an openFDA API key.
FAERS report counts are not incidence rates and do not establish that a drug
caused an event.

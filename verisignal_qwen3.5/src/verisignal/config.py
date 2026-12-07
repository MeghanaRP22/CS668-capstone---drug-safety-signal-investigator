"""Project-wide settings. Override any of them with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from a local .env file (git-ignored). Real environment variables take precedence."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")
DATA = ROOT / "data"
CACHE_DIR = DATA / "cache"
RESULTS_DIR = Path(os.environ.get("VERISIGNAL_RESULTS_DIR", ROOT / "results"))  # override to analyse another set
HARPAZ_XLS = DATA / "raw" / "harpaz" / "timeIndexedReferenceStandard.xls"

# Local model served by Ollama. Every main LLM method uses the same base model, not fine-tuned. The fine-tuning
# experiment (scripts/finetune) passes the fine-tuned model's tag here, and the teacher model's tag.
MODEL = os.environ.get("VERISIGNAL_MODEL", "qwen3.5:4b")

# Fine-tuning experiment only. VERISIGNAL_PAIRS replaces the Harpaz test pairs with another pair list (the training
# pairs, whose drugs are checked against the test drugs on loading). Events missing from the Harpaz definitions take
# their MedDRA terms from EXTRA_EVENT_TERMS. VERISIGNAL_TRACE records every model call to a JSONL file.
PAIRS_FILE = os.environ.get("VERISIGNAL_PAIRS", "")
EXTRA_EVENT_TERMS = DATA / "finetune" / "event_terms.json"
TRACE_FILE = os.environ.get("VERISIGNAL_TRACE", "")
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
NUM_CTX = int(os.environ.get("VERISIGNAL_NUM_CTX", "16384"))

# Free key from https://open.fda.gov/apis/authentication/ raises the limit from 1,000 to 120,000 requests a day.
OPENFDA_API_KEY = os.environ.get("OPENFDA_API_KEY", "")
# Free key from NCBI raises PubMed from 3 to 10 requests a second.
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")

# Earliest report date used anywhere. openFDA FAERS data starts in 2004.
DATA_START = "20040101"

# Months before each label change at which the data is replayed.
CUTOFF_MONTHS = (24, 12, 6)

# "strict": a report counts only if both its first receipt date and its latest-update date are on or before T.
#           openFDA keeps only the latest version of each report, so this is the only setting with no leakage.
# "lenient": only the first receipt date must be on or before T (keeps more reports, but later follow-up
#            information can leak in).
DATE_MODE = os.environ.get("VERISIGNAL_DATE_MODE", "strict")

for d in (CACHE_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)
